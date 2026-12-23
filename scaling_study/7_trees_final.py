import sys,json,glob,time,numpy as np,collections; from private_trees import ih2; from noise_plan import mu_for
me=int(sys.argv[1]); M=json.load(open('bundle_meta.json')); Z=np.load('bundle.npz'); P=json.load(open('dp_plan.json')); g=collections.defaultdict(list)
for f in glob.glob('trees_tune_*.jsonl'):
    for l in open(f): r=json.loads(l); j=dict(r['job']); n=j.pop('n'); j.pop('seed'); g[n,json.dumps(j,sort_keys=True)].append(r['f1'])
best={n:json.loads(max((k for k in g if k[0]==n),key=lambda k:np.mean(g[k]))[1]) for n in M}; json.dump(best,open('trees_best.json','w'))
J=[(n,1.,q) for q in range(1,11) for n in M]+[(n,e,q) for q in range(1,11) for e in (.5,2.,4.,8.) for n in M if n!='CICIDS2017_orig']
done={tuple(json.loads(l)[k] for k in('data','eps','seed')) for f in glob.glob('trees_final_*.jsonl') for l in open(f)}; c={}
def data(n):
    if n not in c:
        if len(c)>7: c.clear()
        X,y,s=Z[n+'|X'],Z[n+'|y'].astype(int),Z[n+'|s']; u=np.clip(np.arcsinh(X.astype(float)/1e-3)/(31. if M[n]['wide'] else 21.5),-1,1); c[n]=[(u[s==i],y[s==i]) for i in range(3)]
    return c[n]
def cm(y,p,k): return np.bincount(y*k+p,minlength=k*k).reshape(k,k).tolist()
for n,e,q in sorted(J,key=lambda t:(t[1]!=1.,t[2]>5,t[2],t[0]))[me::2]:
    if (n,e,q) in done: continue
    t=time.time(); (X,y),(V,v),(U,w)=data(n); k=int(y.max())+1; cr=[m for m in P['cross'] if m!=n] if e==1. and n in P['cross'] else []; b=best[n]
    o=ih2(X,y,[V,U]+[data(m)[2][0] for m in cr],b['T'],b['depth'],b['lr'],q,b['share'],b['sr'],mu_for(e),counts=np.ones(k)); r=dict(data=n,arm='trees',eps=e,seed=q,val=cm(v,o[0],k),test=cm(w,o[1],k),sec=round(time.time()-t,1))
    if cr: r['cross']={m:cm(data(m)[2][1],o[2+i],k) for i,m in enumerate(cr)}
    open(f'trees_final_{me}.jsonl','a').write(json.dumps(r)+'\n')
