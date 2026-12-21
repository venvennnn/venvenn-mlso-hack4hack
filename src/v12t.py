import sys;pass
from joint import *
from hyp_mk import mk
from metric import *
from scipy.stats import norm
exec((lambda s:s[s.index('def challenge('):s.index('def v10_export')])(open('v10.py').read()))
v9,pred,om,oj,ext=pickle.load(open('v10probs.pkl','rb'))
AX=centered(np.array([[-.29,-.3,-.25,1,-.3,.97,-.7]]))[0]
def innov(yr):
    D=data[data.season<=yr];f=D[D.need.fillna(0)<=40];c=f[f.season==yr].groupby('batter_id').fielders_out.agg(n='size',s=lambda x:(x-4).sum())
    t=trajectory(D,yr).reindex(c.index);l=t.base+(yr-2023)*t.velocity;p=ndtr(l);phi=np.exp(-l**2/2)/2.5066
    # one-step posterior update of the trend by this season's own fields (prior sd .35)
    I=c.n*phi**2/(p*(1-p)).clip(1e-4);return .35**2*(phi*(c.s-c.n*p)/(p*(1-p)).clip(1e-4))/(1+.35**2*I)
def seqsig(yr,q): return signals12(q,pred[yr][2],om[yr],oj[yr],ext[yr])
if __name__=='__main__':
    rng=np.random.default_rng(0)
    for yr in (2024,2025):
        T=data[data.season==yr].reset_index(drop=True);z=pd.Categorical(T.label,categories=labels).codes.astype(int);w=(28/T.groupby(['match_id','innings']).id.transform('size')).values
        x=T.batter_id.map(innov(yr)).fillna(0).values;ret=~new_player(T,data[data.season<yr]);print(yr,'innovation sd',x.std().round(3))
        g=pd.factorize(T.match_id)[0];K=g.max()+1;W=rng.multinomial(K,np.ones(K)/K,size=1000).T
        cm=lambda a:np.array([np.bincount(g,weights=w*(z==i)*(a==j),minlength=K) for i in range(7) for j in range(7)])
        fs=lambda M:(lambda c:(2*np.einsum('iib->ib',c)/(c.sum(0)+c.sum(1))).mean(0))(M.reshape(7,7,-1))
        b0=None
        for a in (0,.2,.4,.6,.8):
            q=softmax(np.log(v9[yr])+a*x[:,None]*AX,1);d=challenge(q,w,ret,seqsig(yr,q),1.1);C=cm(d);F=fs(C.sum(1,keepdims=True))[0];ll=np.average(-np.log(q[np.arange(len(z)),z]),weights=w)
            if b0 is None:b0=C
            dd=fs(C@W)-fs(b0@W);print(f'{yr} V10 + {a}*field  F1 {F:.5f}  ll {ll:.5f}  diff sd {dd.std():.5f} P(better) {np.mean(dd>0):.2f} changed {(d!=decide(v9[yr],w)).mean():.3f}',flush=True)
