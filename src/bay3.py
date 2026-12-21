import bay,bay2
from bay2 import *
def ctxcols(t):
    C=[];S=[]
    def cat(s,sd):
        g=pd.get_dummies(pd.Series(np.asarray(s)).astype(str),dtype='float32');C.append(g.values);S.extend([sd]*g.shape[1])
    def num(v,sd):
        v=np.nan_to_num(np.asarray(v,float));v=(v-v.mean())/max(v.std(),1e-3);C.append(v[:,None].astype('float32'));S.append(sd)
    r=t.rate;i2=(t.innings==2).values*1.;br=(t.balls_remaining.values-15)/8
    cat(pd.cut(r,[-1,.5,.8,.999,1,1.2,1.4,1.5,1.6,1.8,2,2.2,2.4,2.5,2.7,3,3.5,4,5,6,1000]),.08);cat(pd.cut(t.batter_balls,[-1,*range(11),12,14,16,19,24,29,34,39,100]),.08)
    cat(pd.cut(t.need,[-1,1,2,3,4,5,6,8,10,15,20,30,40,60,500]),.05);cat(t.lag2,.04);cat(t.wickets,.04);cat(t.bowler_wickets.clip(upper=4),.04);cat(t.venue_id,.04);cat(t.league,.04)
    for j in range(7): cat(t['num%d'%j].clip(upper=3),.05)
    cat(t.prev_ball+(t.ball==1).astype(str),.05);cat(t.innings*100+t.over,.05);cat(t.role+t.innings.astype(str),.05)
    num((1-i2)*br,.2);num(i2*br,.2);num(r.fillna(1.5).clip(0,3.5)*(t.balls_remaining<=12),.2);num(t.bowler_runs.clip(upper=45),.2);num(t.batter_runs.clip(upper=50),.2);num((t.batter_runs/t.batter_balls.clip(lower=1)).clip(upper=4)*t.batter_balls.clip(upper=20),.15)
    return np.concatenate(C,1),np.array(S)
_mm=mixed_matrix
def mm(t,n,hist,src,tr):
    X,sc=_mm(t,n,hist,src,tr);A,S=ctxcols(t);return sparse.csr_matrix(sparse.hstack([X,sparse.csr_matrix(A)])),np.r_[sc,S]
if len(sys.argv)>2 and 'x' in sys.argv[2]: bay.mixed_matrix=mm
class M3(M2):
    # free spin loading in two dimensions instead of one
    def __init__(s,d,**k): super().__init__(d,**k)
if __name__=='__main__':
    yr=int(sys.argv[1]);torch.set_num_threads(1);t0=time.time();nm=sys.argv[2]
    kw={'b':dict(steps=2600),'x':dict(steps=2600),'xk':dict(steps=2600)}[nm]
    if 'nosave' not in sys.argv:
        R=run2(yr,**kw);np.save(f'b3_{nm}_{yr}.npy',R);rep(yr,R,nm);print(time.time()-t0)
