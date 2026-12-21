import sys;pass
from joint import *
from metric import ev,decide,f1w
import torch,time
torch.set_num_threads(2)
def prep(yr,hist,src,dst,T_all):
    u=extended_prefix(src,yr);hlen=len(hist);n=hlen+len(u)
    own=extended_prefix(dst,2026) # each target row's own visible balls (never deduplicated), used only for its form
    # map own prefix rows back to target rows
    t=pd.concat([hist,u,dst,own],ignore_index=True)
    fsrc=data[data.season<=yr];tr=trajectory(fsrc,yr)
    t['is_aux']=0;t.loc[hlen:n-1,'is_aux']=1;m=n+len(dst);t.loc[m:,'is_aux']=1
    t['expected_out']=t.fielders_out.astype(float)-4
    for a,b,x in [(hlen,n,u),(m,len(t),own)]:
        ap=ndtr(x.batter_id.map(tr.base)+(yr-2023)*x.batter_id.map(tr.velocity));t.loc[a:b-1,'expected_out']=np.where(x.need.fillna(0)>40,1.,ap)
    t['own_bound'],t['part_bound'],t['own_dot'],t['stay']=over_counts(t.this_over)
    z=tr.copy();z['base']=0.;z['velocity']=0.
    X,sc=globals()["mixed_matrix"](t,n,hist,src,z)
    X=np.asarray(X.todense(),'float32');keep=X[:n].std(0)>1e-6;keep[0]=True;X=X[:,keep];sc=np.array(sc)[keep]
    inc=np.zeros((len(t),7),'float32');inc[hlen:n]=np.maximum(prefix_inclusion(u,yr),-30);inc[m:]=np.maximum(prefix_inclusion(own,2026),-30)
    bi=pd.Index(p.index);seas=np.array(sorted(fsrc.season.unique()))
    fr=fsrc[fsrc.need.fillna(0)<=40].groupby(['batter_id','season']).fielders_out.agg(n='size',s=lambda x:(x-4).sum()).reset_index()
    y=pd.Categorical(t.label,categories=labels).codes.astype(int)
    fk=np.full(len(t),-1);fk[:hlen]=pd.factorize(hist.match_id+hist.batter_id)[0]
    return dict(X=X,sc=sc,inc=inc,y=y,b=bi.get_indexer(t.batter_id),w=bi.get_indexer(t.bowler_id),s=np.searchsorted(seas,t.season.values),spin=t.spin.values.astype('float32'),n=n,h=hlen,m=m,fk=fk,own=own,
        fb=bi.get_indexer(fr.batter_id),fs=np.searchsorted(seas,fr.season),fn=fr.n.values.astype('float32'),fy=fr.s.values.astype('float32'),NS=len(seas),
        C=np.column_stack([np.ones(len(p)),(p.career_strike_rate-130)/20,(p.career_bat_avg-25)/12,p.role.map({'bat':1,'wk':1,'ar':0,'bowl':-1})]).astype('float32'))
class M(torch.nn.Module):
    def __init__(s,d,KB=4,KW=4,form=True):
        super().__init__();P_=torch.nn.Parameter;z=torch.zeros;s.d=d;s.KB=KB;s.KW=KW;NP=len(p);s.NS=d['NS'];s.DB=KB+1+1+(s.NS-1)
        s.beta=P_(z(d['X'].shape[1],7));s.bm=P_(z(NP,s.DB));s.bL=P_(torch.eye(s.DB).repeat(NP,1,1)*.5);s.wm=P_(z(NP,KW));s.wL=P_(torch.eye(KW).repeat(NP,1,1)*.5)
        F0=torch.tensor([[-0.17,.46,-.06,.28,.2,-.6,-.2],[.26,-.01,.03,-.43,-.01,.32,-.15],[.19,.02,.06,.09,.02,-.12,-.26],[.08,.1,.012,-.06,.1,-.095,.053]])
        W0=torch.tensor([[-.185,.08,-.88,.245,.106,.314,.32],[-.48,-.02,.226,.185,-.019,.26,-.152],[-.168,-.135,.12,-.08,-.133,-.09,.486],[.02,.1,0,-.05,.05,.07,0]])
        s.WB=P_(F0[:KB].clone());s.WW=P_(W0[:KW].clone());s.pw=P_(torch.tensor([-.42,-.05,-.1,.35,-.4,.7,-.05]));s.sp=P_(torch.tensor([-.012,-.016,-.035,.35,-.04,.4,-.647])*.8)
        s.rw=P_(torch.tensor(-1.3));s.fc=P_(torch.tensor([0.,.5,.1,.3]));s.fk=P_(torch.tensor(1.2));s.fx=P_(torch.tensor([-.29,-.3,-.25,1,-.3,.97,-.7])*.4)
        nf=d['fk'].max()+1;s.fm=P_(z(nf));s.fl=P_(z(nf)-.1);s.form=form
    def draw(s,S):
        e=torch.randn(S,len(p),s.DB);b=s.bm+torch.einsum('pij,spj->spi',s.bL.tril(),e);e=torch.randn(S,len(p),s.KW);w=s.wm+torch.einsum('pij,spj->spi',s.wL.tril(),e)
        path=b[...,s.KB+1:s.KB+2]*0+b[...,s.KB+1:s.KB+2];rest=torch.cumsum(b[...,s.KB+2:],-1)*s.rw.exp();pw=torch.cat([path,path+rest],-1);return b,w,pw
    def logits(s,X,b_,w_,s_,sp,D):
        b,w,pw=D;return X@s.beta+b[:,b_][...,:s.KB]@s.WB+w[:,w_]@s.WW+pw[:,b_,s_].unsqueeze(-1)*s.pw+(b[:,b_,s.KB]*torch.where(sp>0,.95,-.64)).unsqueeze(-1)*s.sp
    def kl(s):
        def k(m,L):L=L.tril();return .5*((L**2).sum()+(m**2).sum()-m.numel())-torch.log(torch.diagonal(L,dim1=1,dim2=2).abs()+1e-8).sum()
        return k(s.bm,s.bL)+k(s.wm,s.wL)
def fit(d,steps=2600,B=6000,seed=0,**k):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);t=torch.tensor;m=M(d,**k);n=d['n'];X=t(d['X']);inc=t(d['inc']);y=t(d['y']);b=t(d['b']);w=t(d['w']);s=t(d['s']);sp=t(d['spin']);fk=t(d['fk']);sc=t(d['sc'].astype('float32'))[:,None]
    fb,fs,fn,fy,C=[t(d[q]) for q in('fb','fs','fn','fy','C')];cnt=torch.bincount(fk[:d['h']]).float()
    big=[q for nm,q in m.named_parameters() if nm in('bm','bL','wm','wL')];fp=[m.fm,m.fl];ids={id(q) for q in big+fp};o=torch.optim.Adam([dict(params=big,lr=.03),dict(params=fp,lr=.05),dict(params=[q for q in m.parameters() if id(q) not in ids],lr=.008)],betas=(.9,.99));base=[g['lr'] for g in o.param_groups]
    perm=rng.permutation(n);pos=0;avg=None;na=0
    for it in range(steps):
        f=min(1,(it+1)/50)*(1 if it<steps*.4 else .03+.97*.5*(1+np.cos(np.pi*(it-steps*.4)/(steps*.6))))
        for g,l in zip(o.param_groups,base): g['lr']=l*f
        if pos+B>n: perm=rng.permutation(n);pos=0
        i=t(perm[pos:pos+B]);pos+=B;D=m.draw(1);L_=m.logits(X[i],b[i],w[i],s[i],sp[i],D)[0]+inc[i]
        kf=0.
        if m.form:
            h=fk[i]>=0;q=fk[i][h];sd=m.fl[q].exp();fz=m.fm[q]+sd*torch.randn(len(q));L_=L_.index_add(0,torch.where(h)[0],fz[:,None]*m.fx);kf=((.5*(sd**2+m.fm[q]**2-1)-m.fl[q])/cnt[q]).sum()
        nll=torch.nn.functional.cross_entropy(L_,y[i],reduction='sum')
        pr=(C@m.fc)[fb]+m.fk*D[2][0][fb,fs];lf=-(fy*torch.special.log_ndtr(pr)+(fn-fy)*torch.special.log_ndtr(-pr)).sum()
        loss=(nll+kf)*n/B+m.kl()+lf+.5*((m.beta/sc)**2).sum()+.5*((m.WB**2).sum()+(m.WW**2).sum())+.5*(m.rw+1.5)**2
        o.zero_grad();loss.backward();o.step()
    return m
def predict(m,d,S=120,seed=1):
    # averages over player uncertainty; innings form for each target updated from its own visible balls by quadrature
    torch.manual_seed(seed);t=torch.tensor;n,M_=d['n'],d['m'];N=len(d['X']);gx,gw=np.polynomial.hermite_e.hermegauss(7);gw=gw/gw.sum();T=M_-n;out=np.zeros((T,7));ow=d['own_ix'];fx=m.fx.detach().numpy()
    with torch.no_grad():
        for a in range(S//10):
            D=m.draw(10);r=lambda i,j:m.logits(t(d['X'][i:j]),t(d['b'][i:j]),t(d['w'][i:j]),t(d['s'][i:j]),t(d['spin'][i:j]),D).numpy()
            A=r(n,M_);O=r(M_,N)+d['inc'][M_:]
            if m.form:
                lp=np.zeros((10,T,7));yo=d['y'][M_:]
                for k,g in enumerate(gx):
                    q=O+g*fx;l=np.take_along_axis(q-np.log(np.exp(q-q.max(-1,keepdims=True)).sum(-1,keepdims=True))-q.max(-1,keepdims=True),np.broadcast_to(yo[None,:,None],(10,len(yo),1)),-1)[...,0]
                    for s in range(10): lp[s,:,k]=np.bincount(ow,weights=l[s]*d['own_same'],minlength=T)
                wq=softmax(lp+np.log(gw),axis=-1);out+=sum(wq[...,k][...,None]*softmax(A+g*fx,axis=-1) for k,g in enumerate(gx)).sum(0)
            else: out+=softmax(A,axis=-1).sum(0)
    return out/(S//10*10)
def ownmap(d,dst):
    # extended_prefix keeps source index order: recover the source row and whether the ball was faced by the current striker
    own=d['own'];ix=pd.Series(np.arange(len(dst)),index=dst.id.values);d['own_ix']=ix.reindex(own.id.values).values.astype(int);d['own_same']=(own.batter_id.values==dst.batter_id.values[d['own_ix']]).astype(float)
def run(yr,**k):
    hist=data[data.season<yr];T=data[data.season==yr].reset_index(drop=True);half=T.match_id.isin(T.match_id.unique()[::2]).values;R=np.zeros((len(T),7))
    for mk in ([half,~half] if yr<2026 else [np.ones(len(T),bool)]):
        dst=T[mk].reset_index(drop=True);d=prep(yr,hist,T[~mk].reset_index(drop=True) if yr<2026 else T,dst,T);ownmap(d,dst);m=fit(d,**k);R[mk]=predict(m,d)
        print('rw',m.rw.exp().item(),'field slope',m.fk.item(),'pw',m.pw.detach().numpy().round(2),'form',m.fx.detach().numpy().round(2),flush=True)
    return R
if __name__=='__main__':
    yr=int(sys.argv[1]);t0=time.time();R=run(yr);np.save(f'bay_{yr}.npy',R);print('time',time.time()-t0)
    T=data[data.season==yr].reset_index(drop=True);z=pd.Categorical(T.label,categories=labels).codes.astype(int);w=(28/T.groupby(['match_id','innings']).id.transform('size')).values
    if not os.path.exists(f'sel_{yr}.npy'): np.save(f'sel_{yr}.npy',end_weights(data[data.season<yr],T))
    s=np.load(f'sel_{yr}.npy');v9,pred,om,oj,ext=pickle.load(open('v10probs.pkl','rb'))
    ev(z,v9[yr],w,'V9');ev(z,pred[yr][2],w,'V7')
    for a in (0,.5,.75,1): ev(z,softmax(np.log(R)+a*s,1),w,f'Bayes sel {a}')
    N=softmax(np.log(R)+.75*s,1)
    for a in (.3,.5,.7): ev(z,softmax(a*np.log(N)+(1-a)*np.log(pred[yr][2]),1),w,f'mix {a} with V7')
