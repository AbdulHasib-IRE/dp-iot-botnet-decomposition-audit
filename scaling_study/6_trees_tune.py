import sys,json,os,glob,time,math,numpy as np; from private_trees import ih2; from noise_plan import mu_for; from sklearn.metrics import f1_score
me=int(sys.argv[1]); M=json.load(open('bundle_meta.json')); ONE=lambda y: np.ones(int(y.max())+1); Z=np.load('bundle.npz'); out=f'trees_tune_{me}.jsonl'; done={json.dumps(json.loads(l)['job'],sort_keys=True) for f in glob.glob('trees_tune_*.jsonl') for l in open(f)}; MU=mu_for(1.); J=[]
for q in (1,2):
    for n in M:
        for T,dp,lr in ((300,5,.15),(600,8,.08),(600,10,.08),(1200,8,.04)):
            for sr,sh in ((5,.05),(10,.2)): J.append(dict(n=n,seed=q,T=T,depth=dp,lr=lr,sr=sr,share=sh))
c={}
for j in J[me::2]:
    if json.dumps(j,sort_keys=True) in done: continue
    n=j['n']
    if n not in c: X,y,s=Z[n+'|X'],Z[n+'|y'].astype(int),Z[n+'|s']; u=np.clip(np.arcsinh(X.astype(float)/1e-3)/(31. if M[n]['wide'] else 21.5),-1,1); c={n:(u[s==0],y[s==0],u[s==1],y[s==1])}
    X,y,V,v=c[n]; t=time.time(); p=ih2(X,y,[V],j['T'],j['depth'],j['lr'],j['seed'],j['share'],j['sr'],MU,counts=ONE(y))[0]; open(out,'a').write(json.dumps(dict(job=j,f1=float(f1_score(v,p,average='macro',zero_division=0)),sec=round(time.time()-t,1)))+'\n')
