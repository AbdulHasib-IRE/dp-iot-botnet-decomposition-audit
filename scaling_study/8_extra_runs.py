"""8. Runs added after the main comparison, on the CPU, with the training code of script 5: python 8_extra_runs.py 0 (and 1 for a second process).
Reads extra_plan.json, bundle.npz and unsw10.npz (script 4), writes one file per group to extra/. Finished groups are skipped.
Arms: ours_oldrecipe, *_smallbatch, nonprivate_oldrecipe, nonprivate_*_matched (clipping and noise off), ours_compact (encoding stored
with 64 levels), ours_sp4 to ours_sp64 (noise multiplier of the scaling) and UNSW-NB15 with all ten classes."""
import os,sys,json,math,time,numpy as np,torch; torch.set_num_threads(1); me=int(sys.argv[1]); os.environ['DP_TEST']='.'
src=open('5_private_networks_gpu.py').read(); src=src[:src.index("_c = {}\ndef DATA")]; A_="x, yy = XE[ar, ix], y[ix]"; B_="(d1 ** 2).sum(2) * ((x ** 2).sum(2) + 1)"; C_="s2 = 5 * sig;"; assert all(src.count(q)==1 for q in (A_,B_,C_))
if not os.environ.get('SLOW'): src=src.replace(C_,"XF_=XE.reshape(R*N,d); XN_=(XF_**2).sum(1); of_=ar*N; "+C_).replace(A_,"fl_=(of_+ix).reshape(-1); x, yy = XF_.index_select(0,fl_).view(R,-1,d), y[ix]").replace(B_,"(d1 ** 2).sum(2) * (XN_.index_select(0,fl_).view(R,-1) + 1)")
exec(src)
os.makedirs('extra',exist_ok=True)
P0=PLAN; Z=np.load('bundle.npz'); U=np.load('unsw10.npz'); _c={}
def DATA(n):
    if n not in _c:
        _c.clear(); X,y,s=(U['X'],U['y'],U['s']) if n=='UNSW10' else (Z[n+'|X'],Z[n+'|y'].astype(np.int64),Z[n+'|s']); _c[n]=[(torch.tensor(X[s==i],dtype=F64),torch.tensor(y[s==i].astype(np.int64))) for i in range(3)]
    return _c[n]
info=lambda n: P0['data']['UNSW_NB15'] if n=='UNSW10' else P0['data'][n]
def compact(enc,X,knots=64):
    """the private scaling stored as knots+1 values per feature: public grid positions where the private CDF passes k/knots"""
    d=X.shape[1]; cl=dict(zip(enc.__code__.co_freevars,[c.cell_contents for c in enc.__closure__])); F=cl['F']; q=torch.linspace(0,1,knots+1,dtype=F64)[1:-1]; sg=1-2*(torch.arange(F.shape[1])%2).double(); up=2*sg*(F*sg).cumsum(1); up=torch.cummax(up,1)[0]; e=torch.stack([torch.searchsorted(up[j].contiguous(),q-1e-9) for j in range(d)])   # d x (knots-1) grid cells
    bn=cl['bn']
    def f(V): b=bn(V,K).T.contiguous(); return ((torch.searchsorted(e,b)+torch.searchsorted(e,b,right=True)).double()/knots-1).T
    return f
def run(g):
    n,R=g['data'],len(g['seeds']); (X,y),(Xv,yv),(Xt,yt)=DATA(n); k=int(y.max())+1; i=info(n); t0=time.time(); enc=[encoder(g['enc'],X,y,i['n_benign'],i['wide'],g['sp'] or 1.,s) for s in g['seeds']]; te=(time.time()-t0)/R
    cnt=torch.bincount(y,minlength=k).float(); cw=torch.stack([len(y)/(k*(cnt+(g['cn']*torch.randn(k,generator=torch.Generator(dev).manual_seed(9000+s)) if g['sigma'] else 0)).clamp(min=1)) for s in g['seeds']]); t0=time.time()
    P,cl,sn=train(torch.stack([e(X).float() for e in enc]),y,cw,R,g['B'],g['T'],g['lr'],g['cos'],1.,[g['sigma']]*R,'std',77+g['seeds'][0]); tt=(time.time()-t0)/R; out=[]
    for r,s in enumerate(g['seeds']):
        o=dict(id=g['id'],arm=g['arm'],data=n,eps=g['eps'],seed=s,sp=g['sp'],clip=round(cl[r],4),snr=round(sn[r],4),fit_s=round(te,3),train_s=round(tt,2),val=confusion(P,r,enc[r](Xv).float(),yv,k),test=confusion(P,r,enc[r](Xt).float(),yt,k))
        if g.get('compact'): c=compact(enc[r],X); o['test_compact']=confusion(P,r,c(Xt).float(),yt,k); o['val_compact']=confusion(P,r,c(Xv).float(),yv,k); c=compact(enc[r],X,256); o['test_compact256']=confusion(P,r,c(Xt).float(),yt,k)
        out.append(o)
    return out
if __name__=='__main__':
    G=json.load(open('extra_plan.json'))
    while True:
        todo=[g for g in G if not os.path.exists(f"extra/{g['id']}.json") and not os.path.exists(f"extra/{g['id']}.lock{1-me}")]
        if not todo: break
        g=todo[0]; open(f"extra/{g['id']}.lock{me}",'w').close(); t=time.time(); o=run(g); json.dump(o,open(f"extra/{g['id']}.json",'w')); print(g['id'],round(time.time()-t),'s',flush=True)
