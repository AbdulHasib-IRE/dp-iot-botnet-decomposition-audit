"""Private boosted trees after Maddock et al., CCS 2022 (Iterative Hessian, totally random trees, Newton leaves); eps=None gives no privacy."""
import numpy as np, math, time
def ih2(X,y,Vs,T,depth,lr,seed,share,sr,mu,Q=32,lam=1.0,counts=None):
    """mu: total Gaussian-DP parameter. Vs: list of evaluation matrices. Returns predictions for each."""
    N,d=X.shape; nc=int(y.max())+1; rng=np.random.default_rng(seed); c=np.bincount(y) if counts is None else counts; w=N/(nc*c); w=w/w.max(); wi=w[y]
    s=math.sqrt(T/(mu**2*(1-share))); S=math.sqrt(3); sh=math.sqrt(sr/(mu**2*share))*math.sqrt(d)
    E=[np.linspace(-1,1,Q+1) for _ in range(d)]; F=np.zeros((N,nc),np.float32); G=[np.zeros((len(V),nc),np.float32) for V in Vs]; Yh=np.eye(nc,dtype=np.float32)[y]; wf=wi.astype(np.float32)[:,None]; ar=np.arange(N); L=2**depth
    XT=np.ascontiguousarray(X.astype(np.float32)); VT=[np.ascontiguousarray(V.astype(np.float32)) for V in Vs]; av=[np.arange(len(V)) for V in Vs]
    def pack():
        n=np.array([len(e)-2 for e in E]); M=np.zeros((d,max(1,n.max())))
        for j,e in enumerate(E): M[j,:n[j]]=e[1:-1]
        return M,n
    M,cn=pack(); off=np.arange(nc)[None,:]
    for t in range(T):
        e=np.exp(F-F.max(1,keepdims=True)); p=e/e.sum(1,keepdims=True); g=(p-Yh)*wf; h=2*p*(1-p)*wf
        if t<sr:
            hh=h.sum(1)/2
            for j in range(d):
                ed=E[j]; H=np.bincount(np.clip(np.searchsorted(ed,X[:,j],'right')-1,0,len(ed)-2),hh,len(ed)-1)+rng.normal(0,sh,len(ed)-1); H=np.clip(H,0,None); tg=H.sum()/Q; new=[ed[0]]; acc=0
                for b in range(len(H)):
                    if H[b]>tg:
                        if acc>0 and new[-1]!=ed[b]: new.append(ed[b])
                        new+=[(ed[b]+ed[b+1])/2,ed[b+1]]; acc=0
                    else:
                        acc+=H[b]
                        if acc>=tg: new.append(ed[b+1]); acc=0
                if new[-1]!=1: new.append(1.0)
                E[j]=np.array(new)
            M,cn=pack()
        a=np.zeros(N,np.int64); bs=[np.zeros(len(V),np.int64) for V in Vs]
        for l in range(depth):
            f=rng.integers(0,d,2**l); k=(rng.random(2**l)*np.maximum(cn[f],1)).astype(int); th=np.where(cn[f]>0,M[f,k],0.).astype(np.float32)
            a=2*a+(XT[ar,f[a]]>th[a])
            for i,V in enumerate(VT): bs[i]=2*bs[i]+(V[av[i],f[bs[i]]]>th[bs[i]])
        ix=(a[:,None]*nc+off).ravel(); Gs=np.bincount(ix,g.ravel(),L*nc).reshape(L,nc)+rng.normal(0,s*S,(L,nc)); Hs=np.bincount(ix,h.ravel(),L*nc).reshape(L,nc)+rng.normal(0,s*S,(L,nc))
        val=(np.clip(-Gs/(np.clip(Hs/2,0,None)+lam*(1+s*S)),-2,2)*lr).astype(np.float32); F+=val[a]
        for i in range(len(Vs)): G[i]+=val[bs[i]]
    return [q.argmax(1) for q in G]
