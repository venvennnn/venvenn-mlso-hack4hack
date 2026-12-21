import sys
import bay,bay2,bay3
from bay2 import *
bay.mixed_matrix=bay3.mm
KB=int(os.environ.get('KB','5'));KW=4
def emis(src):
    a=pd.concat([src[[q+'_id','wickets',q+'_balls',q+'_runs','over','batting_team']].set_axis(['p','wk','b','r','over','team'],axis=1) for q in ('batter','non_striker')])
    g=a.groupby('p');n=g.size();E=pd.DataFrame(dict(n=n,share=np.log((n+2)/n.groupby(g.team.first()).transform('mean')),wk=g.wk.mean(),len=np.log(g.b.mean()+3),late=g.over.mean(),sr=(g.r.sum()+60)/(g.b.sum()+45)))
    n2=E.n.copy();E=E.drop(columns='n');E=(E-E.mean())/E.std();E['n']=n2;return E
class M4(M2):
    def __init__(s,d,**k):
        k['KB']=4;super().__init__(d,**k);P_=torch.nn.Parameter;s.KB=KB;s.DB=KB+2+(s.NS-1);NP=len(p)
        s.bm=P_(torch.zeros(NP,s.DB));s.bL=P_(torch.eye(s.DB).repeat(NP,1,1)*.5);W=s.WB.detach();ex=torch.tensor([[.05,.02,-.02,.15,-.1,-.05,-.05]])
        s.WB=P_(torch.cat([W,ex.repeat(KB-4,1)]) if KB>4 else W.clone());J=5;s.ec=P_(torch.zeros(J,4));s.eg=P_(torch.zeros(J,KB+1));s.es=P_(torch.zeros(J)-.2);s.en=P_(torch.zeros(J)+1.)
        E=emis(d['src']);bi=pd.Index(p.index);s.ei=torch.tensor(bi.get_indexer(E.index));s.ey=torch.tensor(E.drop(columns='n').values.astype('float32'));s.enn=torch.tensor(E.n.values.astype('float32'));s.CC=torch.tensor(d['C'])
    def draw(s,S):
        D=super().draw(S);s.last=D;return D
    def kl(s):
        K=super().kl();b,_,pw=s.last;Z_=torch.cat([b[0][:,:s.KB],pw[0][:,-1:]],1)[s.ei];mu=s.CC[s.ei]@s.ec.T+Z_@s.eg.T;v=(2*s.es).exp()+(s.en.exp()/s.enn[:,None]);l=.5*((s.ey-mu)**2/v+torch.log(v)).sum()
        return K+l+.5*(s.eg**2).sum()/.1
bay2.M2=M4
def run4(yr,seeds=(0,),steps=2600):
    hist=data[data.season<yr];T=data[data.season==yr].reset_index(drop=True);half=T.match_id.isin(T.match_id.unique()[::2]).values;out=[np.zeros((len(T),7)) for _ in seeds]
    for mk in ([half,~half] if yr<2026 else [np.ones(len(T),bool)]):
        dst=T[mk].reset_index(drop=True);src=T[~mk].reset_index(drop=True) if yr<2026 else T;d=prep2(yr,hist,src,dst,T);ownmap(d,dst);d['src']=src
        for o,sd in zip(out,seeds): m=fit2(d,steps=steps,seed=sd);o[mk]=predict(m,d)
        print('emission loadings',m.eg.detach().numpy().round(2).tolist(),flush=True)
    return out
if __name__=='__main__':
    yr=int(sys.argv[1]);tag=sys.argv[2];sd=[int(a) for a in sys.argv[3].split(',')];torch.set_num_threads(1);t0=time.time()
    for s_,R in zip(sd,run4(yr,sd)):
        np.save(f'b4_{tag}{s_}_{yr}.npy',R)
        if yr<2026: rep(yr,R,f'{tag}{s_}')
    print(time.time()-t0)
