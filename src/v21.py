"""V21 = 75% V14 + 25% (LightGBM + neural net), blended in log space, then V14's decision rule and two near-tie rules.
Needs v14_probs.npz (from v14.py) and Zoof.npy (out-of-match model scores for 2022-2025, from oof_mlr.py + oof_run.py)."""
from hyb import *
from n import narrow
from hashlib import sha256
import lightgbm as lgb, torch, torch.nn as nn
WEIGHT = .25
torch.set_num_threads(1)
order = [['dot','double','extra','four','single','six','wicket'].index(l) for l in labels]
H = data[data.season < 2026].reset_index(drop=True); T = data[data.season == 2026].reset_index(drop=True)
Zo = c(np.load('Zoof.npy')[:, order]); y = pd.Categorical(H.label, categories=labels).codes.astype(int)
w = (28 / H.groupby(['match_id', 'innings']).id.transform('size')).values
s14 = np.load('v14_probs.npz'); assert (s14['ids'] == T.id.values).all() and list(s14['labels']) == list(labels); P14 = s14['q']
lev = {q: sorted(data[q].dropna().astype(str).unique()) for q in ('pitch','field_plan','prev_ball','lag2','role','bat_hand','b_bowl_style','league')}
power = pd.concat([field_signal(data[data.season == s]).rename(s) for s in range(2022, 2027)], axis=1)

def feat(T, L_):
    F = T['innings over ball score wickets balls_remaining batter_runs batter_balls non_striker_runs non_striker_balls bowler_balls bowler_runs bowler_wickets fielders_out dew spin boundary_m altitude_m temperature_c humidity career_strike_rate career_bat_avg b_career_economy b_career_bowl_sr num0 num1 num2 num3 num4 num5 num6 sr econ'.split()].astype(float).copy()
    F['need'] = T.need.fillna(60).clip(upper=80); F['rate'] = T.rate.fillna(1.5).clip(0, 6); F['r2'] = F.rate.clip(1.5, 3)
    F['e'] = (T.rate < 1) * 1.; F['e1'] = (T.rate <= 1) * 1.; F['hi'] = (T.rate > 2.5) * 1.; F['nw'] = (T.batter_balls < 3) * 1.
    F['pow'] = [power.at[b, s] if b in power.index else 0 for b, s in zip(T.batter_id, T.season)]
    for nm, k in (('bs', T.batter_id + T.spin.astype(str) + T.season.astype(str)), ('b', T.batter_id + T.season.astype(str)), ('w', T.bowler_id + T.season.astype(str))):
        m = pd.DataFrame(L_).groupby(k.values).transform('mean').values
        for j in range(7): F[f'{nm}{j}'] = m[:, j]
    return F.fillna(F.mean())
onehot = lambda T: np.column_stack([pd.get_dummies(pd.Categorical(T[q].astype(str), categories=lev[q]), dtype=float).values for q in lev])
def codes(T, F):
    F = F.copy()
    for q in lev: F[q] = pd.Categorical(T[q].astype(str), categories=lev[q]).codes
    return F
FH, FT = feat(H, Zo), feat(T, c(np.log(P14)))

trees = lgb.train(dict(objective='multiclass', num_class=7, learning_rate=.09, num_leaves=20, max_depth=6, min_data_in_leaf=300, lambda_l2=30, feature_fraction=.35, bagging_fraction=.6, bagging_freq=1, max_bin=63, verbose=-1, num_threads=1, seed=1, deterministic=True, force_row_wise=True),
                  lgb.Dataset(codes(H, FH), y, weight=w, params=dict(max_bin=63)), 110).predict(codes(T, FT))

torch.manual_seed(0); mu, sd = FH.mean(), FH.std().clip(lower=1e-3)
tens = lambda F, D: torch.tensor(np.column_stack([((F - mu) / sd).clip(-5, 5), onehot(D)]).astype('float32'))
X, Xt = tens(FH, H), tens(FT, T); bi, wi = pd.Index(H.batter_id.unique()), pd.Index(H.bowler_id.unique()); ix = lambda i, s: torch.tensor(i.get_indexer(s) + 1)
class Net(nn.Module):
    def __init__(s, k):
        super().__init__(); s.b = nn.Embedding(len(bi) + 1, 8); s.w = nn.Embedding(len(wi) + 1, 8); nn.init.normal_(s.b.weight, 0, .02); nn.init.normal_(s.w.weight, 0, .02)
        s.n = nn.Sequential(nn.Linear(k + 16, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(.25), nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(.25), nn.Linear(128, 7)); s.l = nn.Linear(k, 7)
    def forward(s, x, b, w): return s.n(torch.cat([x, s.b(b), s.w(w)], 1)) + s.l(x)
net = Net(X.shape[1]); emb = [net.b.weight, net.w.weight]
opt = torch.optim.AdamW([dict(params=emb, weight_decay=.5), dict(params=[q for n_, q in net.named_parameters() if not n_.startswith(('b.', 'w.'))], weight_decay=.05)], lr=2e-3)
B, W_, Y_, S_ = ix(bi, H.batter_id), ix(wi, H.bowler_id), torch.tensor(y), torch.tensor(w.astype('float32')); n = len(y); EP, BS = 10, 4096
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP * (n // BS + 1))
for ep in range(EP):
    for k in torch.randperm(n).split(BS):
        loss = (nn.functional.cross_entropy(net(X[k], B[k], W_[k]), Y_[k], reduction='none') * S_[k]).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
net.eval()
with torch.no_grad(): neural = softmax(net(Xt, ix(bi, T.batter_id), ix(wi, T.bowler_id)).numpy().astype(float), 1)

q = softmax((1 - WEIGHT) * c(np.log(P14)) + WEIGHT * c(np.log(.5 * trees + .5 * neural)), 1)
a, *_ = narrow(T, q, np.ones(len(T)))
out = pd.DataFrame(dict(id=T.id, label=labels[a]))
assert np.isfinite(q).all() and out.id.equals(read('test').id) and out.id.is_unique and set(out.label) == set(labels) and len(out) == 30000
out.to_csv('SuperOver-V21.csv', index=False, lineterminator='\n')
np.savez_compressed('v21_probs.npz', q=q, ids=T.id.values.astype('U9'), labels=np.asarray(labels).astype('U6'))
print(sha256(open('SuperOver-V21.csv', 'rb').read()).hexdigest())
