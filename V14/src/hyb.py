from bay import *
from scipy.optimize import minimize
v9,pred,om,oj,ext=pickle.load(open('v10probs.pkl','rb'));c=centered
def comp(yr,tag='x',ref=None):
    T=data[data.season==yr].reset_index(drop=True);B=np.mean([np.log(np.load(f)) for f in [q%yr for q in tag.split('+')]],0)
    R=c(B+.75*np.load(f'sel_{yr}.npy'));V=c(np.log(pred[yr][2]));Df=V-R;V9_=c(np.log(v9[yr]))-V
    g=lambda D,k:pd.DataFrame(D).groupby(k.values).transform('mean').values
    bs=g(Df,T.batter_id);bsp=g(Df,T.batter_id+T.spin.astype(str))-bs;bw=g(Df,T.bowler_id);new=(~T.bowler_id.isin(data[data.season<yr].bowler_id)).values[:,None]
    X=dict(batter=bs,batspin=bsp,bowler=bw,rest=Df-bs-bsp-bw,temp=R*.3,v9=V9_)
    if yr<2026:
        z=pd.Categorical(T.label,categories=labels).codes.astype(int);w=(28/T.groupby(['match_id','innings']).id.transform('size')).values
    else:z=None;w=np.ones(len(T))
    return T,R,X,z,w
def fitw(sets,names,lam=30,pc=False):
    def f(a):
        L_=lam*(a**2).sum()/2;g=lam*a
        for T,R,X,z,w in sets:
            q=softmax(R+sum(x*X[n] for x,n in zip(a,names)),1);L_-=(w*np.log(q[np.arange(len(z)),z])).sum();e=(q-np.eye(7)[z])*w[:,None];g=g+np.array([(e*X[n]).sum() for n in names])
        return L_,g
    return minimize(f,np.full(len(names),.3),jac=True,method='L-BFGS-B').x
mix=lambda S,a,names:softmax(S[1]+sum(x*S[2][n] for x,n in zip(a,names)),1)
def boot(S,A,ref,B=1500):
    T,_,_,z,w=S;g=pd.factorize(T.match_id)[0];K=g.max()+1;W=np.random.default_rng(0).multinomial(K,np.ones(K)/K,size=B).T
    cm=lambda a:np.array([np.bincount(g,weights=w*(z==i)*(a==j),minlength=K) for i in range(7) for j in range(7)]);fs=lambda M:(lambda c:(2*np.einsum('iib->ib',c)/(c.sum(0)+c.sum(1))).mean(0))(M.reshape(7,7,-1))
    C={k:cm(a) for k,a in A.items()}
    for k in A: d_=fs(C[k]@W)-fs(C[ref]@W);print(f'    {k:14s} F1 {fs(C[k].sum(1,keepdims=True))[0]:.5f} vs {ref} {fs(C[k].sum(1,keepdims=True))[0]-fs(C[ref].sum(1,keepdims=True))[0]:+.5f} sd {d_.std():.5f} P(better) {np.mean(d_>0):.2f}')
if __name__=='__main__':
    S={y:comp(y,sys.argv[1] if len(sys.argv)>1 else 'x') for y in (2024,2025)}
    from n import narrow
    for names in (['batter','batspin','bowler'],['batter','batspin','bowler','rest','temp'],['batter','batspin','bowler','rest','temp','v9']):
        for a,b in [(2024,2025),(2025,2024)]:
            x=fitw([S[a]],names);print(dict(zip(names,x.round(2))));q=mix(S[b],x,names);T,_,_,z,w=S[b];ev(z,q,w,f'-> {b} hybrid')
            boot(S[b],{'V7':decide(pred[b][2],w),'V9':decide(v9[b],w),'V12':narrow(T,v9[b],w)[0],'hybrid':decide(q,w),'hybrid+rules':narrow(T,q,w)[0]},'V12')
