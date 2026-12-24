"""10. Plan of the added runs: new splits (A), clipping and noise one at a time (B), clipping norm (C), epsilon 0.1 (D, G), later rows (E), shadow models of the membership attack (F).
Writes added_plan.json with the calibrated noise of every group: python 10_added_plan.py"""
import json,math,numpy as np; from noise_plan import *
from concurrent.futures import ProcessPoolExecutor
D=[n for n in meta if n!='CICIDS2017_orig']; SIX=['NB_Danmini','CICIoT2023','RT_IoT2022','UNSW_NB15','CICIDS2017','DIAD2024']; S2=np.load('splits_added.npz'); G=[]
N0={n:meta[n]['split'][0] for n in D}
def add(st,n,arm,enc,eps,B,T,lr,cos,mode='dp',C=1.,seeds=(1,2,3,4,5),split='main',N=None,tag='',**k):
    N=N or N0[n]; sc=M1/mu_for(eps) if eps else 0; sp=16*sc if enc not in('z','quantNP') else 0; cn=50*sc if mode!='np' or k.get('pcount') else 0
    G.append(dict(id=f"{st}__{n}__{arm}{tag}",stage=st,data=n,arm=arm,enc=enc,eps=eps or 'inf',B=B,T=T,lr=lr,cos=cos,mode=mode,C=C,sp=round(sp,6),cn=round(cn,6),seeds=list(seeds),split=split,N=N,q=min(1.,B/N),eff=(1/(50*sc)**2+(1/sp**2 if sp else 0))**-.5 if mode=='dp' else 0,**k))
ep=lambda N: round(30*N/256)
OLD=lambda N:dict(B=256,T=ep(N),lr=1e-3,cos=False); NEW=dict(B=4096,T=4000,lr=1e-2,cos=True); REF=dict(B=1024,T=4000,lr=3e-3,cos=True)
for n in D:                                                                       # A new random splits
    for a,e,h in (('ours','ours',NEW),('exact_z','z',NEW),('old_setup','z',OLD(N0[n]))): add('A',n,a,e,1.,split='r',save=True,**h)
    add('A',n,'nonprivate_z','z',None,mode='np',split='r',save=True,**REF); add('A',n,'nonprivate_z2','z',None,mode='np',split='r',save=True,init=1,**REF)
    add('A',n,'nonprivate_q','quantNP',None,mode='np',split='r',save=True,**REF)
for n in D:                                                                       # B clipping against noise
    add('B',n,'old_clip','z',1.,mode='clip',**OLD(N0[n])); add('B',n,'z_clip','z',1.,mode='clip',**NEW); add('B',n,'ours_clip','ours',1.,mode='clip',**NEW); add('B',n,'ours_noclip','ours',1.,mode='np',pcount=True,**NEW)
for n in SIX:                                                                     # C clipping threshold
    for C in (.1,.3,3.,10.,30.):
        add('C',n,'old_setup','z',1.,C=C,tag=f'_C{C}',**OLD(N0[n])); add('C',n,'ours','ours',1.,C=C,tag=f'_C{C}',**NEW)
for n in D:                                                                       # D eps 0.1
    for a,e,h in (('ours','ours',NEW),('exact_z','z',NEW),('old_setup','z',OLD(N0[n]))): add('D',n,a,e,.1,**h)
for n in D:                                                                       # E later rows of each file
    sp='official' if n=='UNSW_NB15' else 'order'
    if f'{n}|{sp}' not in S2.files: continue
    N=int((S2[f'{n}|{sp}']==0).sum())
    for a,e,h in (('ours','ours',NEW),('exact_z','z',NEW),('old_setup','z',OLD(N))): add('E',n,a,e,1.,split=sp,N=N,**h)
    add('E',n,'nonprivate_z','z',None,mode='np',split=sp,N=N,**REF)
for n in SIX:                                                                     # F membership: 16 shadow models, each on a random half of all rows
    N=sum(meta[n]['split'])//2
    for part in (0,1):
        sd=tuple(range(1+8*part,9+8*part))
        for a,e,h,eps in (('ours','ours',NEW,1.),('old_setup','z',OLD(N),1.)): add('F',n,a,e,eps,split='shadow',N=N,seeds=sd,tag=f'_{part}',mia=True,**h)
        add('F',n,'nonprivate_z','z',None,mode='np',split='shadow',N=N,seeds=sd,tag=f'_{part}',mia=True,**REF)
        add('F',n,'small_np','z',None,mode='np',split='small',N=2000,seeds=sd,tag=f'_{part}',mia=True,B=256,T=8000,lr=3e-3,cos=True)
        add('F',n,'small_dp','ours',1.,split='small',N=2000,seeds=sd,tag=f'_{part}',mia=True,B=2000,T=2000,lr=1e-2,cos=True)
for n in D:
    add('G',n,'private_meanvar','zlogDP',.1,**NEW); add('G',n,'ours_share22','ours',.1,**NEW)
    g=G[-1]; g['sp']=round(g['sp']/2,6); g['eff']=(1/g['cn']**2+1/g['sp']**2)**-.5            # G two more arms at eps 0.1
if __name__=='__main__':
    K=sorted({(g['q'],g['T'],round(g['eff'],6),g['eps']) for g in G if g['mode']=='dp'}); print(len(G),'groups',len(K),'noise levels',flush=True)
    with ProcessPoolExecutor(2) as ex: R=dict(zip(K,ex.map(calib,K)))
    for g in G: g['sigma'],g['eps_check']=R[(g['q'],g['T'],round(g['eff'],6),g['eps'])] if g['mode']=='dp' else (0.,None)
    json.dump(G,open('added_plan.json','w')); print('max eps/target',max(g['eps_check']/g['eps'] for g in G if g['mode']=='dp'))
    print({s:sum(g['stage']==s for g in G) for s in 'ABCDEFG'})
