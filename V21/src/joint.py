import sys,os,pickle,time
from lib10 import *
from threadpoolctl import threadpool_limits
POW=np.array([-0.40,-0.15,-0.15,0.43,-0.22,0.65,-0.16]);FORM=np.array([-.29,-.3,-.25,1,-.3,.97,-.7])
def jfit(yr,hist,src,dst,opt,it=110):
    u=extended_prefix(src,yr);hlen=len(hist);n=hlen+len(u);t=pd.concat([hist,u,dst],ignore_index=True);tr=trajectory(pd.concat([hist,src]),yr)
    t['is_aux']=((t.index>=hlen)&(t.index<n)).astype(int);t['expected_out']=t.fielders_out.astype(float)-4
    approx=ndtr(u.batter_id.map(tr.base)+(yr-2023)*u.batter_id.map(tr.velocity));t.loc[hlen:n-1,'expected_out']=np.where(u.need.fillna(0)>40,1.,approx)
    t['own_bound'],t['part_bound'],t['own_dot'],t['stay']=over_counts(t.this_over);inc=prefix_inclusion(u,yr)
    X,sc=mixed_matrix(t,n,hist,src,tr)
    ex=[];es=[]
    if 'inn' in opt:
        i2=(t.innings==2).values*1.;br=(t.balls_remaining.values-15)/8.
        for v,s_ in [((1-i2)*br,.2),(i2*br,.2),((1-i2)*t.wickets.values/3.,.1),(i2*(t.need.fillna(99).values<=2),.3),(i2*(t.need.fillna(99).values==1),.3),(i2*(t.rate.fillna(0).values==1),.4),(i2*(t.balls_remaining.values<=2),.2)]: ex.append(sparse.csr_matrix(v[:,None]));es.append(s_)
    if ex: X=sparse.hstack([X]+ex,format='csr');sc=np.r_[sc,es]
    m=len(sc);y=pd.Categorical(t.label[:n],categories=labels).codes;G=np.eye(7)[y]
    scale=1/np.sqrt(1/sc**2+.11*np.asarray(X[:n].power(2).sum(0)).ravel());X=X.multiply(scale).tocsr();reg=(scale/sc)**2
    offset,groups=random_design(t,tr,n)
    def block(idx,x,axis,sd):
        k=idx.max()+1;N=np.bincount(idx[:n],weights=np.broadcast_to(x,len(idx))[:n]**2,minlength=k);C=np.zeros((7,7));C[:,0]=axis*sd
        U=np.zeros(7);U[0]=((axis*sd)**2).sum();groups.append((idx,k,np.broadcast_to(np.asarray(x,float),len(idx)),C,1/np.sqrt(1+.105*N[:,None]*U)))
    if 'seas' in opt: block(pd.factorize(t.batter_id+t.season.astype(str))[0],1,POW,opt['seas'])
    if 'form' in opt:
        # innings-long form: shared by all historical balls of the same batter-innings; independent for prefixes/targets
        key=np.r_[(hist.match_id+hist.batter_id).values,np.array(['~%d'%i for i in range(len(t)-hlen)],object)];w=np.r_[np.ones(hlen),np.zeros(len(t)-hlen)]
        block(pd.factorize(key)[0],w,FORM,opt['form'])
    blocks=[X];sizes=[m]
    for idx,k,v,C,pre in groups: blocks.append(sparse.csr_matrix((v,idx,np.arange(len(t)+1)),shape=(len(t),k)));sizes.append(k)
    M=sparse.hstack(blocks,format='csr');A=M[:n];B=A.T.tocsr();sl=[slice(i,i+l) for i,l in zip(np.cumsum(sizes)[:-1],sizes[1:])]
    def project(x):
        x=x.reshape(-1,7);w=x.copy()
        for (_,k,v,C,pre),s in zip(groups,sl): w[s]=(x[s]*pre)@C.T
        return w
    def obj(x):
        w=project(x);a=x.reshape(-1,7);g=a.copy();g[:m]*=reg[:,None]
        for (_,k,v,C,pre),s in zip(groups,sl): g[s]*=pre**2
        S=A@w+offset[:n];S[hlen:]+=inc;q=softmax(S,axis=1);loss=.5*(a*g).sum()-np.log(q[np.arange(n),y].clip(1e-50)).sum();gr=B@(q-G)
        for (_,k,v,C,pre),s in zip(groups,sl): gr[s]=(gr[s]@C)*pre
        return loss,(g+gr).ravel()
    f=minimize(obj,np.zeros(M.shape[1]*7),jac=True,method='L-BFGS-B',options=dict(maxiter=it,ftol=1e-10))
    return centered(M[n:]@project(f.x)+offset[n:])
def jyear(yr,opt,it=110):
    hist=data[data.season<yr];T=data[data.season==yr];half=T.match_id.isin(T.match_id.unique()[::2]).values;r=np.zeros((len(T),7))
    for mk in ([half,~half] if yr<2026 else [np.ones(len(T),bool)]): r[mk]=jfit(yr,hist,T[~mk] if yr<2026 else T,T[mk],opt,it)
    return r
def score(yr,Lg,name,sel=None):
    T=data[data.season==yr].reset_index(drop=True);z=pd.Categorical(T.label,categories=labels).codes;P=softmax(Lg,axis=1);f,ll=eval9(T,z,P);print(f'{yr} {name:26s} F1 {f.mean():.5f} ll {ll:.5f}',f.round(3),flush=True)
if __name__=='__main__':
    V={'v10ext':{},'inn':dict(inn=1),'seas15':dict(inn=1,seas=.35),'form':dict(inn=1,seas=.35,form=.4)}
    with threadpool_limits(1):
        for nm,o in V.items():
            t0=time.time();r=jyear(2025,o);np.save(f'j_{nm}_2025.npy',r);score(2025,r,nm);print(round(time.time()-t0),'s',flush=True)
