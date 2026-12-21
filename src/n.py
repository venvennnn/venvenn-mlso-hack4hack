from v12t import *
def narrow(t,q,w,pm=.27,tm=.06):
    a=decision_weighted(q,w);den=w@q+np.bincount(a,weights=w,minlength=7);i=np.arange(len(a));hit=np.bincount(a,weights=w*q[i,a],minlength=7)
    u=(q-hit/den)/den*w.sum();k=np.argsort(-u,axis=1)[:,1];gap=u[i,a]-u[i,k]
    P=(t.spin.values==0)&(a==3)&(k==5)&(gap<pm);L=(t.wickets.values>=7)&(a==4)&(k==0)&(gap<tm);return np.where(P|L,k,a),P,L,a
