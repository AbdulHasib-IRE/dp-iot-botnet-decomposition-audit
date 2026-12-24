"""11. Added runs on the CPU with the training code of script 5: python 11_added_runs.py 0 (and 1 for a second process). Reads added_plan.json, splits_added.npz and
bundle.npz (script 4), writes added/<group>.json and, for the membership attack and the explanations, added/<group>.npz. Finished groups are skipped."""
import os,sys,json,math,time,numpy as np,torch; torch.set_num_threads(1); me=int(sys.argv[1]); os.environ['DP_TEST']='.'; os.makedirs('added',exist_ok=True)
src=open('5_private_networks_gpu.py').read(); src=src[:src.index("_c = {}\ndef DATA")]
def rep(a,b):
    global src; assert src.count(a)==1,(src.count(a),a); src=src.replace(a,b)
rep("s2 = 5 * sig;","XF_=XE.reshape(R*N,d); XN_=(XF_**2).sum(1); of_=ar*N; yF_=y.reshape(-1); s2 = 5 * sig;")
rep("x, yy = XE[ar, ix], y[ix]","fl_=(of_+ix).reshape(-1); x, yy = XF_.index_select(0,fl_).view(R,-1,d), yF_.index_select(0,fl_).view(R,-1)")
rep("(d1 ** 2).sum(2) * ((x ** 2).sum(2) + 1)","(d1 ** 2).sum(2) * (XN_.index_select(0,fl_).view(R,-1) + 1)")
rep("priv = bool(sig[0] > 0)","priv = bool(sig[0] > 0) or CLIP_ONLY")
rep("        if priv: snr +=","        if priv and not CLIP_ONLY: snr +=")
exec(src); CLIP_ONLY=False; f1=lambda M: float(np.mean([2*M[i][i]/max(1,sum(M[i])+sum(r[i] for r in M)) for i in range(len(M))]))
P0=PLAN; Z=np.load('bundle.npz'); S2=np.load('splits_added.npz'); O='added/'; _d={}
def data(n):
    if n not in _d: _d.clear(); _d[n]=(torch.tensor(Z[n+'|X'],dtype=F64),torch.tensor(Z[n+'|y'].astype(np.int64)),torch.tensor(Z[n+'|s'].astype(np.int64)))
    return _d[n]
def parts(g,s):
    n=g['data']; X,y,s0=data(n)
    if g['split'] in('main','r','order','official'):
        t=s0 if g['split']=='main' else torch.tensor(S2[f"{n}|{'r%d'%s if g['split']=='r' else g['split']}"].astype(np.int64)); return [torch.nonzero(t==i)[:,0] for i in range(3)]
    r=np.random.default_rng([991,(s-1)//2,len(y)]); pool=np.random.default_rng([992,len(y)]).permutation(len(y)); pool=np.sort(pool[:4000] if g['split']=='small' else pool[:len(y)//2*2])
    p=r.permutation(pool); h=len(p)//2; assert h==g['N']; i=np.sort(p[:h] if s%2 else p[h:]); return [torch.tensor(i),torch.tensor(pool),torch.tensor(np.setdiff1d(pool,i))]
def logits(P,r,V): a=(V@P[0][r].T+P[1][r]).clamp(min=0); a=(a@P[2][r].T+P[3][r]).clamp(min=0); return a@P[4][r].T+P[5][r]
def run(g):
    global CLIP_ONLY
    n,R=g['data'],len(g['seeds']); X,y,_=data(n); k=int(y.max())+1; i=P0['data'][n]; pt=[parts(g,s) for s in g['seeds']]; assert all(len(p[0])==g['N'] for p in pt)
    ini=g.get('init',0)*50; enc=[encoder(g['enc'],X[p[0]],y[p[0]],i['n_benign'],i['wide'],g['sp'] or 1.,s) for p,s in zip(pt,g['seeds'])]; Y=torch.stack([y[p[0]] for p in pt])
    cnt=torch.stack([torch.bincount(q,minlength=k).float() for q in Y]); cw=torch.stack([g['N']/(k*(cnt[r]+(g['cn']*torch.randn(k,generator=torch.Generator(dev).manual_seed(9000+s)) if g['cn'] else 0)).clamp(min=1)) for r,s in enumerate(g['seeds'])])
    if g['split']=='small': cw=torch.ones_like(cw)
    CLIP_ONLY=g['mode']=='clip'; sg=g['sigma'] if g['mode']=='dp' else 0.
    P,cl,sn=train(torch.stack([e(X[p[0]]).float() for e,p in zip(enc,pt)]),Y,cw,R,g['B'],g['T'],g['lr'],g['cos'],g['C'],[sg]*R,'std',77+g['seeds'][0]+ini); out=[]; conf=[]
    for r,s in enumerate(g['seeds']):
        o=dict(id=g['id'],stage=g['stage'],arm=g['arm'],data=n,eps=g['eps'],C=g['C'],split=g['split'],seed=s,clip=round(cl[r],4),snr=round(sn[r],4))
        if g.get('mia'):
            pool=pt[r][1]; L=logits(P,r,enc[r](X[pool]).float()).double(); lp=torch.log_softmax(L,1).gather(1,y[pool][:,None])[:,0]; q=torch.log(-torch.expm1(lp.clamp(max=-1e-12))); conf.append((lp-q).float().numpy()); m=np.isin(pool.numpy(),pt[r][0].numpy()); o['in_f1']=confusion(P,r,enc[r](X[pt[r][0]]).float(),y[pt[r][0]],k); o['test']=confusion(P,r,enc[r](X[pt[r][2]]).float(),y[pt[r][2]],k); conf.append(m)
        else: o['val'],o['test']=(confusion(P,r,enc[r](X[pt[r][j]]).float(),y[pt[r][j]],k) if len(pt[r][j]) else None for j in (1,2))
        out.append(o)
    if conf: np.savez_compressed(O+g['id']+'.npz',conf=np.stack(conf[::2]),member=np.stack(conf[1::2]))
    if g.get('save'): np.savez_compressed(O+g['id']+'.npz',**{f'p{j}':p.numpy() for j,p in enumerate(P)})
    return out
if __name__=='__main__':
    G=json.load(open('added_plan.json'))
    if len(sys.argv)>2: G=[g for g in G if g['id'] in sys.argv[2:]]
    t0=time.time()
    while True:
        todo=[g for g in G if not os.path.exists(O+g['id']+'.json') and not os.path.exists(O+g['id']+f'.lock{1-me}')]
        if not todo: break
        g=todo[0] if me==0 else todo[-1]; open(O+g['id']+f'.lock{me}','w').close(); t=time.time(); o=run(g); json.dump(o,open(O+g['id']+'.tmp','w')); os.replace(O+g['id']+'.tmp',O+g['id']+'.json'); print(g['id'],round(time.time()-t),'s',np.round([f1(q['test']) for q in o],3).tolist(),f'left {len(todo)-1}',flush=True)
