import bay
from bay import *
_up=usage_prior
def zero_usage(h,s): return _up(h,s)*0
bay_mixed=mixed_matrix
def prep2(yr,hist,src,dst,T_all):
    import lib10
    g=bay_mixed.__globals__;old=g['usage_prior'];g['usage_prior']=zero_usage
    try:d=prep(yr,hist,src,dst,T_all)
    finally:g['usage_prior']=old
    u=_up(hist,src);cn=pd.concat([hist[hist.delivery==1],src]).bowler_id.value_counts();u=u.replace([np.inf,-np.inf],np.nan).dropna();bi=pd.Index(p.index)
    d['ui']=bi.get_indexer(u.index);d['uy']=((u-u.mean())/u.std()).values.astype('float32');d['un']=cn.reindex(u.index).values.astype('float32')
    # every earlier ball in the over identifies its bowler, wickets included
    if yr<2026:
        x=src.sort_values('delivery').groupby(['match_id','innings','over'],sort=False).tail(1)
    else: x=src
    G=x.groupby('bowler_id');N=(x.delivery-1).groupby(x.bowler_id).sum();K=G.num5.sum();N=N[N>0];K=K.reindex(N.index)
    d['wi']=bi.get_indexer(N.index);d['wn']=N.values.astype('float32');d['wk']=K.values.astype('float32')
    d['C2']=np.column_stack([np.ones(len(p)),(p.career_economy.fillna(8.2)-8.2)/.6,(p.career_bowl_sr.fillna(19.5)-19.5)/3,p.bowl_style.str.contains('spin')*1.]).astype('float32');return d
CT=np.array([-.33,-.07,-.05,-.12,-.30,-.13,1.],'float32')
class M2(M):
    def __init__(s,d,**k):
        super().__init__(d,**k);P_=torch.nn.Parameter;s.uc=P_(torch.zeros(4));s.ug=P_(torch.zeros(s.KW));s.us=P_(torch.tensor(-.3));s.wc=P_(torch.tensor([-2.5,0.,0.,0.]))
def fit2(d,steps=5000,B=6000,seed=0,ex=True,lrs=1.,**k):
    M_old=bay.M;lt={}
    def mk_(d_,**kk): 
        m=M2(d_,**kk);t=torch.tensor;C2=t(d['C2']);ui,uy,un,wi,wn,wk=[t(d[q]) for q in('ui','uy','un','wi','wn','wk')];okl=m.kl
        dr=m.draw
        def draw(S):
            D=dr(S);lt['w']=D[1];return D
        m.draw=draw
        def kl():
            K=okl()
            if not ex:return K
            W=lt['w'][0];mu=(C2@m.uc)[ui]+W[ui]@m.ug;v=(2*m.us).exp()+6/un;l=.5*((uy-mu)**2/v+torch.log(v)).sum()
            e=(C2@m.wc)[wi]+(W@m.WW@t(CT))[wi];return K+l+(torch.nn.functional.softplus(e)*wn-e*wk).sum()
        m.kl=kl;return m
    bay.M=mk_
    try:return bay.fit(d,steps,B,seed,**k)
    finally:bay.M=M_old
def run2(yr,only=None,**k):
    hist=data[data.season<yr];T=data[data.season==yr].reset_index(drop=True);half=T.match_id.isin(T.match_id.unique()[::2]).values;R=np.zeros((len(T),7))
    for mk in ([half,~half] if yr<2026 else [np.ones(len(T),bool)]):
        dst=T[mk].reset_index(drop=True);d=prep2(yr,hist,T[~mk].reset_index(drop=True) if yr<2026 else T,dst,T);ownmap(d,dst);m=fit2(d,**k);R[mk]=predict(m,d)
    return R
def rep(yr,R,nm):
    T=data[data.season==yr].reset_index(drop=True);z=pd.Categorical(T.label,categories=labels).codes.astype(int);w=(28/T.groupby(['match_id','innings']).id.transform('size')).values
    if not os.path.exists(f'sel_{yr}.npy'): np.save(f'sel_{yr}.npy',end_weights(data[data.season<yr],T))
    s=np.load(f'sel_{yr}.npy');v9,pred,*_=pickle.load(open('v10probs.pkl','rb'));N=softmax(np.log(R)+.75*s,1)
    ev(z,N,w,f'{yr} {nm}');nb=(~T.bowler_id.isin(data[data.season<yr].bowler_id)).values;print('   new-bowler ll',np.average(-np.log(N[nb,z[nb]]),weights=w[nb]).round(4))
    for a in (.35,.5): ev(z,softmax(a*np.log(N)+(1-a)*np.log(pred[yr][2]),1),w,f'   mix {a} V7')
if __name__=='__main__':
    yr=int(sys.argv[1]);torch.set_num_threads(1)
    for nm,k in {'A':{'long':dict(ex=False,steps=5000)},'B':{'evid':dict(steps=2600)},'C':{'evid+K6':dict(steps=5000)}}[sys.argv[2]].items():
        t0=time.time();R=run2(yr,**k);np.save(f'b2_{nm}_{yr}.npy',R);rep(yr,R,nm);print(time.time()-t0,flush=True)
