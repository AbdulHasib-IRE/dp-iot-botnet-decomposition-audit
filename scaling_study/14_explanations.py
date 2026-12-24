"""14. Integrated gradients of the models trained on the added splits: agreement with the non-private model and a permutation check: python 14_explanations.py"""
import sys; sys.argv=['x','9']; exec(open('11_added_runs.py').read().split("if __name__=='__main__'")[0]); from scipy.stats import spearmanr
G={g['id']:g for g in json.load(open('added_plan.json'))}; OUT='explanations.json'; J=json.load(open(OUT)) if os.path.exists(OUT) else {}
ARM=('nonprivate_z','nonprivate_z2','nonprivate_q','old_setup','exact_z','ours')
def ig(P,r,E,E0,steps=32):
    c=logits(P,r,E).argmax(1); D=E-E0; S=torch.zeros_like(E)
    for j in range(steps):                                                                          # midpoint rule from the common baseline row
        x=(E0+(j+.5)/steps*D).requires_grad_(True); S+=torch.autograd.grad(logits(P,r,x).gather(1,c[:,None]).sum(),x)[0]
    A=D*S/steps; L=lambda z: logits(P,r,z).gather(1,c[:,None])[:,0]; gap=float((A.sum(1)-(L(E)-L(E0.expand_as(E)))).abs().mean()/(L(E)-L(E0.expand_as(E))).abs().mean()); return A.abs().mean(0).numpy(),gap
for n in P0['data']:
    if n=='CICIDS2017_orig' or n in J or not all(os.path.exists(f'{O}A__{n}__{a}.npz') for a in ARM): continue
    X,y,_=data(n); k=int(y.max())+1; i=P0['data'][n]; res=[]; W={a:[torch.tensor(np.load(f'{O}A__{n}__{a}.npz')[f'p{j}']) for j in range(6)] for a in ARM}
    for r,s in enumerate((1,2,3,4,5)):
        tr,_,te=parts(G[f'A__{n}__ours'],s); rg=np.random.default_rng(4000+s); sub=te[torch.tensor(np.sort(rg.choice(len(te),min(2000,len(te)),False)))]; b=X[tr].median(0)[0][None]; V={}; F={}; d=X.shape[1]; o=dict(split=s,d=d,gap={},imp={})
        for a in ARM:
            g=G[f'A__{n}__{a}']; e=encoder(g['enc'],X[tr],y[tr],i['n_benign'],i['wide'],g['sp'] or 1.,s); V[a],o['gap'][a]=ig(W[a],r,e(X[sub]).float(),e(b).float()); o['imp'][a]=V[a].round(6).tolist()
            f=lambda Q: f1(confusion(W[a],r,e(Q).float(),y[te],k)); pm=lambda cols: (lambda Q:(Q.__setitem__((slice(None),cols),X[te][torch.tensor(rg.permutation(len(te)))][:,cols]),Q)[1])(X[te].clone()); f0=f(X[te]); top=np.argsort(-V[a])
            F[a]=dict(f=f0,top={m:f0-f(pm(top[:m].tolist())) for m in (1,5,10)},rnd={m:float(np.mean([f0-f(pm(rg.choice(d,m,False).tolist())) for _ in range(5)])) for m in (1,5,10)})
        o['rho']={a:float(spearmanr(V[a],V['nonprivate_z'])[0]) for a in ARM[1:]}; o['rhoq']={'ours':float(spearmanr(V['ours'],V['nonprivate_q'])[0])}; o['ov']={a:len(set(np.argsort(-V[a])[:10])&set(np.argsort(-V['nonprivate_z'])[:10]))/10 for a in ARM[1:]}; o['perm']=F; res.append(o)
    J[n]=res; json.dump(J,open(OUT,'w')); m=lambda k: {a:round(float(np.mean([q[k][a] for q in res])),3) for a in ARM[1:]}
    print(n,'rho',m('rho'),'top10',m('ov'),'gap',round(max(max(q['gap'].values()) for q in res),3),'drop10 top/rnd',{a:(round(np.mean([q['perm'][a]['top'][10] for q in res]),2),round(np.mean([q['perm'][a]['rnd'][10] for q in res]),2)) for a in ARM},flush=True)
