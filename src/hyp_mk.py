import joint,numpy as np
rd=joint.random_design
def mk(sb,sr,st):
    def f(t,tr,n):
        base,g=rd(t,tr,n);out=[]
        for i,(idx,k,v,C,pre) in enumerate(g):
            s=[sb,sr,st,st,1][i];C2=C*s;out.append((idx,k,v,C2,1/np.sqrt(1+.105*np.bincount(idx[:n],weights=v[:n]**2,minlength=k)[:,None]*(C2**2).sum(0))))
        return base,out
    return f
