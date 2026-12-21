from cls import *
from hashlib import sha256
S={y:comp3(y) for y in (2024,2025)};N=['batter','batspin','bowler'];x=fitw([S[2024],S[2025]],N);print('weights',dict(zip(N,x.round(3))))
if not os.path.exists('sel_2026.npy'):np.save('sel_2026.npy',end_weights(data[data.season<2026],data[data.season==2026].reset_index(drop=True)))
import hyb
s=comp3(2026);T=s[0];q=mix(s,x,N);assert np.isfinite(q).all();w=np.ones(30000);b,P,L,a=narrow(T,q,w)
np.savez_compressed('v14_probs.npz',q=q,ids=T.id.values.astype('U9'),labels=np.asarray(labels).astype('U6'))
o=pd.DataFrame(dict(id=T.id,label=labels[b]));assert o.id.equals(read('test').id) and o.id.is_unique and set(o.label)==set(labels) and len(o)==30000
o.to_csv('SuperOver-V14.csv',index=False,lineterminator='\n');print(o.label.value_counts().to_dict(),'rules',P.sum(),L.sum(),sha256(open('SuperOver-V14.csv','rb').read()).hexdigest())
