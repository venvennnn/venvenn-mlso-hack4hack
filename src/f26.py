import sys
nm=sys.argv[2]
from bay3 import *
torch.set_num_threads(1);R=run2(2026,steps=2600);np.save(f'b3_{nm}_2026.npy',R);print('ok',nm)
