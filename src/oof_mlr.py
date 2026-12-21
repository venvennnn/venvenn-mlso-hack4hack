import os
os.environ.setdefault('OMP_NUM_THREADS','2')
from oof_load import *
from scipy import sparse
from scipy.special import softmax
from scipy.optimize import minimize
D=pd.concat([tr,te],ignore_index=True)
D=D.join(pl,on='batter_id').join(pl.add_prefix('b_'),on='bowler_id').join(ve.drop(columns='league'),on='venue_id')
D['need']=D.target-D.score; D['rate']=D.need/D.balls_remaining
D['spin']=D.field_plan.str.startswith('spin').astype(int)
to=D.this_over.fillna('')
for k,t in enumerate([r'\.','1','2','3','4','6','W','wd']): D['n'+str(k)]=to.str.count(t)
D['bnd']=D.n4+D.n5
s=to.str.split(); D['lag2']=s.str[-2].fillna('-'); D['lag3']=s.str[-3].fillna('-')
D['prev']=D.prev_ball.fillna('-')
D['bbc']=D.batter_balls.clip(upper=25)
class Design:
    def __init__(s,d): s.d=d;s.B=[];s.pen=[];s.names=[]
    def cat(s,v,sd,name=None):
        v=s.d[v] if isinstance(v,str) else v
        c,u=pd.factorize(v); n=len(c)
        s.B.append(sparse.csr_matrix((np.ones(n),c,np.arange(n+1)),shape=(n,len(u)))); s.pen+= [1/sd**2]*len(u)
        s.names+=[(name or v.name,x) for x in u]; return s
    def num(s,v,sd,name=None):
        v=s.d[v] if isinstance(v,str) else pd.Series(v)
        nm=name or v.name; v=np.nan_to_num(np.asarray((v-v.mean())/v.std(),float))
        s.B.append(sparse.csr_matrix(v[:,None])); s.pen.append(1/sd**2); s.names.append((nm,0)); return s
    def fit(s,mask,y,it=150,off=None,wt=None):
        X=sparse.hstack(s.B,format='csr'); pen=np.array(s.pen)[:,None]
        A=X[mask]; sc=(pen+0.11*np.asarray(A.power(2).sum(0)).T)**-.5
        A=A.multiply(sc.T).tocsr(); AT=A.T.tocsr(); R=pen*sc**2; n=A.shape[0]; yy=y[mask]; Y=np.eye(7)[yy]
        o=0 if off is None else off[mask]
        def f(w):
            w=w.reshape(-1,7); Q=softmax(A@w+o,axis=1); 
            return -np.log(Q[np.arange(n),yy]).sum()+.5*(R*w*w).sum(), (AT@(Q-Y)+R*w).ravel()
        r=minimize(f,np.zeros(X.shape[1]*7),jac=True,method='L-BFGS-B',options=dict(maxiter=it,ftol=1e-9))
        s.w=r.x.reshape(-1,7)*sc; s.nit=r.nit
        return X@s.w+(0 if off is None else off)
def ctx(d,players=True):
    m=Design(d)
    for c,sd in dict(pitch=1,dew=1,innings=1,fielders_out=1,field_plan=1,prev=1,role=.5,bat_hand=.5,b_bowl_style=.5,league=.1,venue_id=.1,over=.3,ball=.2,wickets=.2,lag2=.2,bowler_wickets=.1,bnd=.5,n7=1,n0=.2,n6=.3).items(): m.cat(c,sd)
    for c in 'career_strike_rate career_bat_avg b_career_economy b_career_bowl_sr boundary_m altitude_m balls_remaining temperature_c humidity'.split(): m.num(c,1)
    m.cat(d.bbc.clip(upper=15).astype(int).rename('bb'),.4); m.num('bbc',1); m.num(d.batter_runs.clip(upper=60),1)
    m.num((d.batter_runs/d.batter_balls.clip(lower=1)).clip(upper=4),1,'sr'); m.num((d.bowler_runs/d.bowler_balls.clip(lower=1)).clip(upper=4),1,'ec')
    m.cat(pd.cut(d.rate,[-1,.5,.8,1,1.2,1.4,1.5,1.6,1.8,2,2.2,2.5,2.7,3,3.5,4,5,6,1e4]).astype(str),.5,'rate')
    m.cat(d.pitch+d.spin.astype(str),.4,'ps'); m.cat(d.dew.astype(str)+d.spin.astype(str),.4,'ds'); m.cat(d.pitch+d.field_plan,.2,'pp')
    m.cat(d.bat_hand+d.b_bowl_style,.4,'hs'); m.num(d.rate.fillna(1.5).clip(1.5,3)*d.bbc,1,'rb')
    if players:
        m.cat('batter_id',.4);m.cat('bowler_id',.4)
        m.cat(d.batter_id+d.spin.astype(str),.25,'bspin')
    return m
