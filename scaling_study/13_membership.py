"""13. Likelihood-ratio membership attack: every model is the target once; its complement is left out, so each row has 7 shadow models with it and 7 without it.
Reads added/F__*.npz (script 11), writes membership.json: python 13_membership.py"""
import numpy as np,os,json
from scipy.stats import rankdata
O='added/'
def auc(s,m): r=rankdata(s); n1=m.sum(); n0=len(m)-n1; return (r[m].sum()-n1*(n1+1)/2)/(n1*n0)
def tpr(s,m,a): t=np.quantile(s[~m],1-a,method='higher'); return float((s[m]>t).mean())
def attack(n,arm):
    f=[O+f'F__{n}__{arm}_{p}.npz' for p in (0,1)]
    if not all(map(os.path.exists,f)): return None
    z=[np.load(q) for q in f]; C=np.nan_to_num(np.concatenate([q['conf'] for q in z]).astype(float),posinf=30,neginf=-30); M=np.concatenate([q['member'] for q in z]); R=len(C); out=[]
    for r in range(R):
        q=[k for k in range(R) if (M[k]!=M[r]).all()]; assert len(q)==1; o=np.ones(R,bool); o[[r,q[0]]]=False; c,m=C[o],M[o]; assert (m.sum(0)==7).all() and len(c)==14
        mi=np.where(m,c,0).sum(0)/7; mo=np.where(~m,c,0).sum(0)/7; v=(np.where(m,c-mi,c-mo)**2).sum(0)/12; v=v+.1*np.median(v)+1e-9
        L=((C[r]-mo)**2-(C[r]-mi)**2)/(2*v); out.append([auc(C[r],M[r]),auc(L,M[r]),tpr(L,M[r],.01),tpr(C[r],M[r],.01)])   # columns: loss AUC, ratio AUC, ratio TPR at 1% FPR, loss TPR
    return np.array(out)
if __name__=='__main__':
    J={a:{n:attack(n,a).tolist() for n in ['NB_Danmini','CICIoT2023','RT_IoT2022','UNSW_NB15','CICIDS2017','DIAD2024']} for a in ('small_np','nonprivate_z','small_dp','old_setup','ours')}; json.dump(J,open('membership.json','w'))
    for a in J: print(a,{n:np.mean(v,0).round(4).tolist() for n,v in J[a].items()})
