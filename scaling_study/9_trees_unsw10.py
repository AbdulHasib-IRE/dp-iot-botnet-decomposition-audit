"""9. Private trees on UNSW-NB15 with all ten classes, settings chosen for UNSW_NB15 on validation data: python 9_trees_unsw10.py 0 (and 1)."""
import sys,json,os,time,numpy as np; from private_trees import ih2; from noise_plan import mu_for
me=int(sys.argv[1]); U=np.load('unsw10.npz'); X,y,s=U['X'],U['y'].astype(int),U['s']; b=json.load(open('trees_best.json'))['UNSW_NB15']; w=json.load(open('bundle_meta.json'))['UNSW_NB15']['wide']
u=np.clip(np.arcsinh(X.astype(float)/1e-3)/(31. if w else 21.5),-1,1); d=[(u[s==i],y[s==i]) for i in range(3)]; k=int(y.max())+1; cm=lambda y,p: np.bincount(y*k+p,minlength=k*k).reshape(k,k).tolist(); out=f'trees_unsw10_{me}.jsonl'
done={json.loads(l)['seed'] for l in open(out)} if os.path.exists(out) else set()
for q in range(1,11)[me::2]:
    if q in done: continue
    t=time.time(); o=ih2(d[0][0],d[0][1],[d[1][0],d[2][0]],b['T'],b['depth'],b['lr'],q,b['share'],b['sr'],mu_for(1.),counts=np.ones(k))
    open(out,'a').write(json.dumps(dict(data='UNSW10',arm='trees',eps=1.0,seed=q,val=cm(d[1][1],o[0]),test=cm(d[2][1],o[1]),sec=round(time.time()-t,1)))+'\n')
