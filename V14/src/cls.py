from hyb import *
from sklearn.metrics import roc_auc_score
from n import narrow
tag=['b3_b_%d.npy','b3_x_%d.npy','b4_e0_%d.npy']
def comp3(yr): return comp(yr,'+'.join(tag))
if __name__=='__main__':
    S={y:comp3(y) for y in (2024,2025)};N=['batter','batspin','bowler'];Q={}
    for a,b in [(2024,2025),(2025,2024)]:
        T,R,X,z,w=S[b];q=mix(S[b],fitw([S[a]],N),N);P={'V7':pred[b][2],'V9':v9[b],'Bayes':softmax(R,1),'hyb':q};Q[b]=q
        print(b,'%8s'%'',' '.join('%18s'%l for l in labels))
        for k,p_ in P.items():
            o=[]
            for j in range(7):
                yj=z==j;l=-np.average(yj*np.log(p_[:,j])+(1-yj)*np.log(1-p_[:,j]),weights=w);o.append(f'{roc_auc_score(yj,p_[:,j],sample_weight=w):.4f}/{l:.5f}')
            print('%8s'%k,' '.join('%18s'%x for x in o))
        # smoothed F1: average over many one-ball-per-innings test-like resamples of matches is noisy; instead average F1 over perturbed decision targets
        rng=np.random.default_rng(1);K=pd.factorize(T.match_id)[0];r={k:[] for k in P}
        for s in range(60):
            nz=np.exp(rng.normal(0,.04,7))
            for k,p_ in P.items(): pp=p_*nz;pp/=pp.sum(1,keepdims=True);r[k].append(f1w(z,decide(pp,w),w).mean())
        print('F1 averaged over 60 slightly jittered decision rules',{k:round(np.mean(v),5) for k,v in r.items()})
    np.savez('hybq.npz',q24=Q[2024],q25=Q[2025])
