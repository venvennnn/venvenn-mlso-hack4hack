from oof_mlr import *
d=D[:len(tr)].copy(); y=d.y.values.astype(int);n=len(d)
fold=pd.factorize(d.match_id)[0]%5
m=ctx(d);Z=np.zeros((n,7))
for f in range(5):
    z=m.fit(fold!=f,y,100);Z[fold==f]=z[fold==f]
np.save('Zoof.npy',Z);Q=softmax(Z,axis=1);print(-np.log(Q[np.arange(n),y]).mean())
