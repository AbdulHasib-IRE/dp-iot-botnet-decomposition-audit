"""15. Noise multiplier at eps=1 against the number of training rows, for the two recipes and for a fixed sampling rate"""
import json; from noise_plan import *
N=[2000,5000,10000,20000,40000,80000,160000,320000,1000000,3000000]; R={}
for n in N:
    for k,(B,T,sp) in dict(default=(256,round(30*n/256),50.),tuned=(4096,4000,(1/2500+1/256)**-.5),rate=(.05*n,600,50.)).items():
        q=min(1.,B/n); s,e=calib((q,T,sp,1.)); R[f'{k}|{n}']=dict(B=B,T=T,q=q,sigma=s,eps=e,rel=s/(q*n)); print(k,n,round(s,3),'sigma/B %.6f'%(s/(q*n)),flush=True)
json.dump(R,open('accounting.json','w'))
