import numpy as np
from scipy.special import softmax
def decide(q,w=None,it=60):
    w=np.ones(len(q)) if w is None else w
    mass=w@q;count=mass.copy();hits=mass*.4
    for _ in range(it):
        den=count+mass;a=((q-hits/den)/den).argmax(1)
        count=.7*count+.3*np.bincount(a,weights=w,minlength=7);hits=.7*hits+.3*np.bincount(a,weights=w*q[np.arange(len(a)),a],minlength=7)
    return a
def f1w(z,a,w):
    cm=np.bincount(z*7+a,weights=w,minlength=49).reshape(7,7);return 2*cm.diagonal()/(cm.sum(0)+cm.sum(1))
def ev(z,Q,w,name=''):
    a=decide(Q,w);f=f1w(z,a,w);ll=np.average(-np.log(Q[np.arange(len(z)),z]),weights=w)
    ca=np.bincount(a,weights=w,minlength=7);ex=2*np.bincount(a,weights=w*Q[np.arange(len(a)),a],minlength=7)/(ca+w@Q)
    print(f'{name:28s} F1 {f.mean():.5f} expF1 {ex.mean():.5f} ll {ll:.5f}',f.round(3),flush=True);return f.mean(),ll
