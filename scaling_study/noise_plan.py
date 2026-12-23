import json,math,warnings,numpy as np; warnings.filterwarnings('ignore')
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import norm; from scipy.optimize import brentq
from opacus.accountants import PRVAccountant
DELTA=1e-5; mu_for=lambda eps: brentq(lambda u: norm.cdf(-eps/u+u/2)-math.exp(eps)*norm.cdf(-eps/u-u/2)-DELTA,1e-3,20)
meta=json.load(open('bundle_meta.json')); EPS=[.5,1,2,4,8]; M1=mu_for(1.)
def eps_of(m,q,T,sp):
    a=PRVAccountant(); a.history=([(sp,1.0,1)] if sp else [])+[(m,q,T)]; return a.get_epsilon(DELTA)
def calib(a):
    q,T,sp,eps=a; mu=math.sqrt(mu_for(eps)**2-1/sp**2); m=max(.45,q*math.sqrt(T)/mu*.9)      # start near the Gaussian-DP value
    lo=hi=None; x=m
    for _ in range(14):
        e=eps_of(x,q,T,sp)
        if e>eps: lo=(x,e)
        else: hi=(x,e)
        if lo and hi:
            if hi[0]/lo[0]<1.002: break
            x=math.exp((math.log(lo[0])+math.log(hi[0]))/2)
        else: x=x*(e/eps)**1.1*(1.02 if e>eps else .97)
    assert hi and hi[1]<=eps; return hi[0],hi[1]
if __name__=='__main__':
    main=[n for n in meta if n!='CICIDS2017_orig']; J={}; G=[]
    nb={n:(2 if n=='RT_IoT2022' else 1) for n in meta}
    ARMS={'ours':'ours','no_balance':'ours_nobal','flat_hist':'flat','bisection':'bisect','private_meanvar':'zlogDP','private_meannorm':'meannorm','private_robust':'robust','exact_z':'z','z_adaptclip':'z','z_globaladapt':'z'}
    cross=['NB_Danmini','NB_Ecobee','NB_Philips','NB_PT737E','NB_PT838','NB_XCS1002','NB_XCS1003']; FREE=('z','quantNP')
    def add(n,arm,enc,eps,B,T,lr,cos,rule='std',seeds=range(1,11)):
        N,d=meta[n]['split'][0],meta[n]['shape'][1]; sc=M1/mu_for(eps) if eps else 0; sp=16*sc if enc not in FREE else 0; cn=50*sc; key=None
        if eps: eff=(1/cn**2+(1/sp**2 if sp else 0))**-.5; key=(min(1.,B/N),T,round(eff,6),eps); J[key]=None
        G.append(dict(id=f"{n}__{arm}__e{eps or 'inf'}",data=n,arm=arm,enc=enc,eps=eps or 'inf',B=B,T=T,lr=lr,cos=cos,C=1.,rule=rule,sp=round(sp,6),cn=round(cn,6),seeds=list(seeds),cross=bool(eps==1 and n in cross and arm in('ours','exact_z')),cost=round(.25+min(B,N)/4096*d/105,3),key=key))
    for n in meta:
        full=n!='CICIDS2017_orig'
        for a,e in ARMS.items():
            if full or a in('ours','exact_z'): add(n,a,e,1.,4096,4000,1e-2,True,{'z_adaptclip':'adapt','z_globaladapt':'ga'}.get(a,'std'))
        add(n,'old_setup','z',1.,256,round(30*meta[n]['split'][0]/256),1e-3,False)
        add(n,'nonprivate_z','z',None,1024,4000,3e-3,True); add(n,'nonprivate_quantile','quantNP',None,1024,4000,3e-3,True)
        if full:
            for eps in EPS:
                if eps!=1:
                    for a in('ours','exact_z','private_meanvar'): add(n,a,ARMS[a],float(eps),4096,4000,1e-2,True)
    keys=list(J); print(len(G),'groups',sum(len(g['seeds']) for g in G),'runs',len(keys),'noise levels')
    with ProcessPoolExecutor(2) as ex: R=list(ex.map(calib,keys))
    S=dict(zip(keys,R)); print('largest eps/target',max(r[1]/k[3] for k,r in S.items()),'smallest',min(r[1]/k[3] for k,r in S.items()))
    for g in G: k=g.pop('key'); g['sigma']=S[k][0] if k else 0.; g['eps_check']=S[k][1] if k else None
    order={n:i for i,n in enumerate(meta)}; G.sort(key=lambda g:(g['eps'] not in (1.,'inf'),order[g['data']]))
    json.dump(dict(data={n:dict(meta[n],n_benign=nb[n]) for n in meta},cross=cross,delta=DELTA,groups=G,n_runs=sum(len(g['seeds']) for g in G)),open('dp_plan.json','w'))
