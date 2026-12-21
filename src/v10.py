import os, sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score, log_loss

root = Path(".")  # Directory containing the extracted CSV files


def read(name):
    return pd.read_csv(root / (name + ".csv"))


d = pd.concat([read("train"), read("test")], ignore_index=True)


p = read("players").set_index("player_id")
d = (
    d.join(p, on="batter_id")
    .join(p.add_prefix("b_"), on="bowler_id")
    .join(read("venues").set_index("venue_id").drop(columns="league"), on="venue_id")
)
labels = np.sort(d.label.dropna().unique())


d["need"] = d.target - d.score
d["rate"] = d.need / d.balls_remaining
d["sr"] = d.batter_runs / d.batter_balls.clip(lower=1)
d["econ"] = d.bowler_runs / d.bowler_balls.clip(lower=1)
d["pace"] = d.score / (120 - d.balls_remaining)
d["spin"] = d.field_plan.str.startswith("spin").astype(int)
d["lag2"] = d.this_over.str.split().str[-2].fillna("-")
for token, k in zip([".", "1", "2", "4", "6", "W", "wd"], range(7)):
    d["num" + str(k)] = d.this_over.fillna("").str.count(token if k else r"\.")
data = d


def decision(q):
    # Fixed point for expected macro F1. Derivative accounts for predicted class volume.
    mass = q.sum(0)
    count = mass.copy()
    hits = mass * 0.18
    for _ in range(45):
        den = count + mass
        a = ((q - hits / den) / den).argmax(1)
        count = 0.8 * count + 0.2 * np.bincount(a, minlength=7)
        hits = 0.8 * hits + 0.2 * np.bincount(
            a, weights=q[np.arange(len(a)), a], minlength=7
        )
    return a


from scipy import sparse
from scipy.optimize import minimize
from scipy.special import log_ndtr


def field_signal(source):
    # Estimate the latent preference for five outside the circle, excluding forced fields.
    g = source[source.need.fillna(0) <= 40].groupby("batter_id").fielders_out
    count = g.size().reindex(p.index, fill_value=0).to_numpy()[:, None]
    successes = (
        (g.sum() - 4 * g.size()).reindex(p.index, fill_value=0).to_numpy()[:, None]
    )
    grid = np.linspace(-5.5, 5.5, 241)
    ll = successes * log_ndtr(grid) + (count - successes) * log_ndtr(-grid)
    features = np.column_stack(
        [
            np.ones(len(p)),
            (p.career_strike_rate - 130) / 20,
            (p.career_bat_avg - 25) / 12,
            p.role.map({"bat": 1, "wk": 1, "ar": 0, "bowl": -1}),
        ]
    )
    mean = np.zeros((len(p), 1))
    sd = 1.6
    for step in range(10):
        weights = softmax(ll - 0.5 * ((grid - mean) / sd) ** 2, axis=1)
        post = weights @ grid
        coef = np.linalg.lstsq(features, post, rcond=None)[0]
        mean = (features @ coef)[:, None]
        sd = np.sqrt((weights * (grid - mean) ** 2).sum() / len(p))
    return pd.Series(post, index=p.index)


def power_features_local(d, n, year):
    train = d.iloc[:n]
    t = d.iloc[n:]
    power = field_signal(train)
    v = d.batter_id.map(power)
    if year == 2026:
        v.iloc[n:] = t.batter_id.map(field_signal(d))
    else:
        half = t.match_id.isin(t.match_id.unique()[::2])
        for j in [half, ~half]:
            v.loc[t.index[j]] = t[j].batter_id.map(
                field_signal(pd.concat([train, t[~j]]))
            )
    d["latent_power"] = v




def fit(d, n, y, Y, latent, steps, offset=None, aux_start=None):
    conditional = aux_start is not None
    priors = []
    blocks = []
    penalties = []
    names = []

    def cat(s, sd=1, name=None):
        if isinstance(s, str):
            s = d[s]
        codes, values = pd.factorize(s, use_na_sentinel=False)
        blocks.append(
            sparse.csr_matrix(
                (np.ones(len(d)), codes, np.arange(len(d) + 1)),
                shape=(len(d), len(values)),
            )
        )
        if name in ("vs", "bat", "bowl"):
            # Correlated random effects, in alphabetical outcome order.
            factors = {
                "bat": [
                    [-0.42, 0.46, -0.06, -0.27, 0.61, -0.12, -0.20],
                    [0.23, -0.01, 0.03, -0.46, -0.01, 0.36, -0.14],
                    [0.17, 0.02, 0.065, 0.08, 0.035, -0.11, -0.26],
                    [0.09, 0.005, 0.016, -0.065, 0.02, -0.11, 0.07],
                ],
                "bowl": [
                    [-0.16, 0.08, -0.85, 0.23, 0.11, 0.29, 0.30],
                    [-0.53, -0.02, 0.21, 0.22, -0.02, 0.30, -0.16],
                    [-0.17, -0.13, 0.12, -0.08, -0.13, -0.08, 0.48],
                    [0.02, -0.03, 0, -0.05, -0.01, 0.07, 0],
                ],
                "vs": [[-0.015, -0.02, -0.035, 0.35, -0.045, 0.40, -0.6]],
            }
            if not latent:
                factors = {
                    "bat": [
                        [-0.31, 0.32, -0.03, 0.04, 0.43, -0.34, -0.10],
                        [0.04, -0.12, 0.02, 0.45, -0.16, -0.34, 0.11],
                        [-0.09, -0.02, -0.04, -0.11, -0.03, -0.06, 0.35],
                        [0.20, 0, 0.05, -0.12, 0.02, -0.15, 0],
                    ],
                    "bowl": [
                        [-0.40, 0.03, -0.36, 0.25, 0.05, 0.32, 0.11],
                        [-0.34, -0.06, 0.46, 0.06, -0.07, 0.09, -0.14],
                        [0.08, 0.11, -0.06, 0.09, 0.11, 0.10, -0.43],
                        [0.04, -0.06, 0, -0.1, -0.02, 0.14, 0],
                    ],
                    "vs": [[-0.015, -0.02, -0.035, 0.29, -0.045, 0.33, -0.505]],
                }
            F = np.array(factors[name])
            cov = F.T @ F + np.eye(7) * (0.052 if name != "vs" else 0.032) ** 2

            if not latent:
                cov = F.T @ F + np.eye(7) * (0.065 if name != "vs" else 0.04) ** 2
            priors.append(
                (
                    slice(len(penalties), len(penalties) + len(values)),
                    np.linalg.inv(cov),
                )
            )
        penalties.extend([1 / sd**2] * len(values))
        names.extend([str(name or s.name) + "=" + str(v) for v in values])

    def num(s, sd=0.6, name=None):
        if isinstance(s, str):
            s = d[s]
        v = s.fillna(s[:n].median()).to_numpy(float)
        v = (v - v[:n].mean()) / max(v[:n].std(), 0.001)
        blocks.append(sparse.csr_matrix(v[:, None]))
        penalties.append(1 / sd**2)
        names.append(name or s.name)

    for (
        c
    ) in "pitch dew innings fielders_out field_plan prev_ball role bat_hand b_bowl_style".split():
        if conditional and c == "fielders_out":
            num(d.expected_out, 0.60)
        else:
            cat(c)
    for (
        c
    ) in "career_strike_rate career_bat_avg b_career_economy b_career_bowl_sr boundary_m altitude_m wickets".split():
        num(c)
    if latent:
        num("latent_power", 1.2)
    num(d.rate.fillna(1.6).clip(0, 3.5))
    num(d.batter_balls.clip(upper=25))
    num(d.sr.clip(upper=4))
    num(d.econ.clip(upper=4))
    num("balls_remaining")
    for c in "league venue_id over ball wickets lag2 bowler_wickets".split():
        cat(c, 0.035)
    cat(
        pd.cut(
            d.rate,
            [
                -1,
                0.5,
                0.8,
                1,
                1.2,
                1.4,
                1.5,
                1.6,
                1.8,
                2,
                2.2,
                2.4,
                2.5,
                2.7,
                3,
                3.5,
                4,
                5,
                6,
                1000,
            ],
        ),
        0.080,
    )
    cat(
        pd.cut(d.batter_balls, [-1, *range(11), 12, 14, 16, 19, 24, 29, 34, 39, 100]),
        0.080,
    )
    cat("batter_id", 0.42, "bat")
    cat("bowler_id", 0.42, "bowl")
    advanced(cat, num, d)
    if conditional:
        # Conditional prefixes need their own intercept and pressure terms.
        cat("is_aux", 0.3)
        num(d.is_aux * d.rate.fillna(1.6).clip(0, 3), 0.05)
        num(d.is_aux * d.batter_balls.clip(0, 15), 0.05)
        num(d.is_aux * d.expected_out, 0.05)
        num(d.is_aux * d.num6.clip(0, 2), 0.05)
        num(d.is_aux * d.spin, 0.05)
        num(d.batter_balls.clip(upper=10) * d.is_aux, 0.04)
        num(d.season_swing, 0.04)
        num(d.power_contrast, 0.06)
        num(d.reset, 0.11)
        num(d.fresh_bound, 0.14)
        num(d.own_bound, 0.13)
        num(d.stay, 0.1)
        num(d.part_bound, 0.05)
        num(d.own_dot, 0.06)
        num(d.prev_wide, 0.08)
        num(d.prev_bdy, 0.1)
        num(d.demand, 0.15)
    X = sparse.hstack(blocks, format="csr")
    reg = np.array(penalties)[:, None]
    for sl, P in priors:
        reg[sl] = np.diag(P).mean() * (0.20 if latent else 0.45)
    scale = (reg + 0.11 * np.asarray(X[:n].power(2).sum(0)).T) ** -0.5
    X = X.multiply(scale.T).tocsr()
    reg = reg * scale**2
    A = X[:n]
    B = A.T.tocsr()

    def obj(w):
        w = w.reshape(-1, 7)
        logits = A @ w
        if conditional:
            logits += offset[:n]
            # In this subset the facing batter is identifiable only after a non-wicket.
            logits[aux_start:, 6] = -100.0
        q = softmax(logits, axis=1)
        R = reg * w
        for sl, P in priors:
            R[sl] = (w[sl] @ P) * scale[sl] ** 2
        loss = -np.log(q[np.arange(n), y[:n]]).sum() + 0.5 * (w * R).sum()
        return loss, (B @ (q - Y) + R).ravel()

    r = minimize(
        obj,
        np.zeros(X.shape[1] * 7),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": steps, "ftol": 1e-10},
    )
    print("fit", r.nit, r.fun / n)
    w = r.x.reshape(-1, 7)
    if conditional:
        return X[n:] @ w + offset[n:]
    q = softmax(X @ w, axis=1)
    return q, pd.DataFrame(w * scale, index=names, columns=labels)


def context(cat, num, d):
    for j in range(7):
        c = "num" + str(j)
        cat(d[c].clip(upper=3), 0.046)
    cat((d.num3 + d.num4).clip(upper=3), 0.055, "boundaries")
    cat(pd.cut(d.need, [-1, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 40, 60, 500]), 0.042)
    cat(pd.cut(d.bowler_runs, [-1, 0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 1000]), 0.04)
    cat(d.bat_hand + d.b_bowl_style, 0.22, "matchup")
    cat(d.pitch + d.spin.astype(str), 0.2, "spinpitch")
    cat(d.dew.astype(str) + d.spin.astype(str), 0.2, "wetspin")
    cat(d.prev_ball + "_" + (d.ball == 1).astype(str), 0.045, "first")
    cat(d.field_plan + d.fielders_out.astype(str), 0.05, "plan")
    cat(d.innings * 10 + d.over, 0.045, "phase")
    num(d.rate.fillna(1.6).clip(0, 3.5) * (d.balls_remaining <= 6), 0.3, "finish")
    num(d.rate.fillna(1.6).clip(0, 3.5) * (d.balls_remaining <= 12), 0.3, "late")
    num(d.bowler_runs.clip(upper=45))
    num(d.batter_runs.clip(upper=50))


def advanced(cat, num, d):
    context(cat, num, d)
    cat(d.num6.clip(upper=2), 0.7, "wides")
    cat((d.batter_balls < 3).astype(int), 0.7, "new")
    cat((d.batter_balls == 0).astype(int), 0.17, "zero")
    cat(d.prev_ball.replace({"6": "4", "2": "1", ".": "1"}), 0.6, "last")
    num((d.num3 + d.num4).clip(upper=4), 0.2, "hit")
    num(d.batter_balls.clip(upper=10), 0.22, "settling")
    num(d.rate.fillna(1.55).clip(1.55, 2.9), 0.6, "needrate")
    cat((d.rate < 1.05).astype(int), 0.6, "low")
    cat((d.rate > 2.5).astype(int), 0.5, "high")
    cat((d.over == 20).astype(int), 0.2, "end")
    num((d.num6 == 1).astype(int), 0.2, "wide")
    num(d.num3.clip(upper=4), 0.25, "fours")
    cat(d.batter_id + d.spin.astype(str), 0.36, "vs")
    num(d.rate.fillna(1.6).clip(1.5, 3.0), 0.6, "pressure")
    num(
        d.rate.fillna(1.6).clip(1.5, 3.0) * d.batter_balls.clip(upper=20),
        0.5,
        "setpressure",
    )
    cat(
        (d.rate > 2.5).astype(int) * 10 + (d.batter_balls < 3).astype(int),
        0.2,
        "newpressure",
    )
    cat((d.rate < 1).astype(int), 0.6, "easy")
    cat((d.rate <= 1).astype(int), 0.6, "easy2")
    cat((d.num3 + d.num4 >= 2).astype(int), 0.2, "two")


def rewind(src):
    # Earlier deliveries with an identifiable striker, walking back to the last wicket.
    records = []
    for i, row in enumerate(src.itertuples()):
        balls = [row.batter_balls, row.non_striker_balls]
        runs = [row.batter_runs, row.non_striker_runs]
        tokens = row.this_over.split() if isinstance(row.this_over, str) else []
        side = 0
        left = row.balls_remaining
        score = row.score
        for j in reversed(range(len(tokens))):
            u = tokens[j]
            if u == "W":
                break
            if u in ("1", "3"):
                side = 1 - side
            r = 0 if u == "." else 1 if u == "wd" else int(u)
            score -= r
            if u != "wd":
                left += 1
                balls[side] -= 1
                runs[side] -= r
            if balls[side] < 0 or runs[side] < 0:
                break
            records.append(
                (
                    i,
                    side,
                    balls[side],
                    runs[side],
                    left,
                    score,
                    tokens[j - 1] if j else "-",
                    tokens[:j].count("wd"),
                    j,
                    {".": 0, "2": 1, "3": 1, "wd": 2, "4": 3, "1": 4, "6": 5}[u],
                )
            )
    z = pd.DataFrame(
        records,
        columns=[
            "ix",
            "side",
            "bb",
            "br",
            "left",
            "points",
            "prev",
            "wd",
            "j",
            "result",
        ],
    )
    a = src.iloc[z.ix].reset_index(drop=True)
    z["bat"] = a.batter_id.where(z.side == 0, a.non_striker_id)
    z["bowl"] = a.bowler_id
    z["spin"] = a.spin
    z["pressure"] = ((a.target - z.points) / z.left).fillna(1.55).clip(0, 3.3)
    z["sr"] = z.br / z.bb.clip(lower=1)
    z["size"] = a.boundary_m
    z["dew"] = a.dew
    z["pitch"] = a.pitch
    z["plan"] = a.field_plan
    z["inn"] = a.innings
    z["strike"] = z.bat.map(p.career_strike_rate)
    z["avg"] = z.bat.map(p.career_bat_avg)
    z["economy"] = a.b_career_economy
    z["bsr"] = a.b_career_bowl_sr
    z["hand"] = z.bat.map(p.bat_hand)
    z["style"] = a.b_bowl_style
    return z




def residual_history(src, w):
    from sklearn.linear_model import LogisticRegression

    z = rewind(src)
    X = pd.get_dummies(
        z.drop(columns=["bat", "bowl", "side", "ix", "result"]), dtype=float
    )
    X = X.fillna(X.mean())
    X = (X - X.mean()) / X.std().clip(lower=0.1)
    X["new"] = (z.bb < 3).astype(float)
    X["easy"] = (z.pressure < 1).astype(float)
    X["wide"] = (z.wd >= 2).astype(float)
    X["exp"] = z.bb.clip(upper=25) / 25
    X["high"] = z.pressure.clip(1.5, 3)
    E = {}
    for tag in ["bat", "bowl"]:
        key = tag + "=" + z[tag]
        effect = w.reindex(key).fillna(0).values
        if tag == "bat":
            effect += w.reindex("vs=" + z.bat + z.spin.astype(str)).fillna(0).values
        E[tag] = effect
    out = {}
    for tag, other in [("bat", "bowl"), ("bowl", "bat")]:
        A = np.column_stack([X.values, E[other]])
        m = LogisticRegression(C=0.1, max_iter=400)
        m.fit(A, z.result)
        Q = m.predict_proba(A)
        R = np.eye(6)[z.result] - Q

        def aggregate(mask, by):
            R1 = pd.DataFrame(R[mask], index=by[mask]).groupby(level=0).sum()
            V = pd.DataFrame((Q * (1 - Q))[mask], index=by[mask]).groupby(level=0).sum()
            return (R1 / (V + 3)).add_prefix("res")

        h = aggregate(np.ones(len(z), bool), z[tag])
        if tag == "bat":
            diff = aggregate(z.spin == 1, z.bat).subtract(
                aggregate(z.spin == 0, z.bat), fill_value=0
            )
            h = h.join(diff.add_prefix("vs"))
        out[tag] = h
    return out


import numpy as np, pandas as pd

from sklearn.linear_model import Ridge


def history(src, dst, w, d, n):
    # Infer player tendencies from pre-delivery information only.
    # Rewind singles and threes to identify who faced each earlier legal ball.
    counts = np.zeros((len(src), 2, 7))
    for i, seq in enumerate(src.this_over.fillna("")):
        side = 0
        for tok in reversed(seq.split()):
            if tok == "W":
                break
            if tok in ("1", "3"):
                side = 1 - side
            counts[i, side, [".", "1", "2", "3", "4", "6", "wd"].index(tok)] += 1
    adjust = np.zeros((len(dst), 7))
    residuals = residual_history(src, w)
    for tag in ["bat", "bowl"]:
        key = "batter_id" if tag == "bat" else "bowler_id"
        if tag == "bat":
            z = []
            for side, prefix in enumerate(["batter", "non_striker"]):
                a = pd.DataFrame(counts[:, side, :], index=src[prefix + "_id"])
                a["balls"] = src[prefix + "_balls"].values
                a["runs"] = src[prefix + "_runs"].values
                a["new"] = (a.balls <= 2) * 1.0
                a["wkts"] = src.wickets.values
                a["pos"] = (
                    src.wickets.values
                    - (src.batter_balls.values < src.non_striker_balls.values) * 1.0
                )
                a["fast"] = 1 - src.spin.values
                a["boundary"] = a[4] + a[5]
                a["opponent"] = src.b_career_economy.fillna(8).values
                a["size"] = src.boundary_m.values
                a["pressure"] = src.rate.fillna(1.5).clip(upper=3).values
                z.append(a)
            z = pd.concat(z)
            total = z.groupby(level=0).sum()
            X = total.iloc[:, :6].copy()
            X = (X + np.array([4, 4, 1, 0.2, 1.5, 1.5])).div(
                X.sum(axis=1) + 12.2, axis=0
            )
            X["sr"] = (total.runs + 120) / (total.balls + 90)
            X["balls"] = z.balls.groupby(level=0).mean()
            X["new"] = z.new.groupby(level=0).mean()
            for c in ["opponent", "size", "pressure", "fast"]:
                X[c] = z[c].groupby(level=0).mean()
            splits = []
            for style in [0, 1]:
                S = z[z.fast == style].groupby(level=0).sum().reindex(X.index).fillna(0)
                splits.append((S.boundary + 4) / (S.iloc[:, :6].sum(axis=1) + 15))
            X["diff"] = splits[0] - splits[1]
            K = src.groupby(key)
            X["field"] = K.fielders_out.mean()
            X["field_first"] = (
                src[src.innings == 1]
                .groupby(key)
                .fielders_out.mean()
                .reindex(X.index)
                .fillna(4.4)
            )
            X["field_corrected"] = (
                (
                    src.fielders_out
                    - 4.44
                    - (src.innings - 1)
                    * ((src.balls_remaining - 4) / 22).clip(0, 1)
                    * 0.65
                )
                .groupby(src[key])
                .mean()
            )
            X["wickets"] = z.wkts.groupby(level=0).mean()
            X["freq"] = np.log1p(z.groupby(level=0).size())
            X["order"] = z.pos.groupby(level=0).mean()
            X["role"] = p.role.map({"bat": 1, "ar": 0, "bowl": -1, "wk": 1})
            X["hand"] = (p.bat_hand == "L").astype(float)
            features = ["career_strike_rate", "career_bat_avg"]
        else:
            total = src.groupby(key)[["num" + str(j) for j in range(7)]].sum()
            X = (total + np.array([5, 4, 1, 2, 2, 1, 1])).div(
                total.sum(axis=1) + 16, axis=0
            )
            a = src.groupby(key)[
                ["bowler_balls", "bowler_runs", "bowler_wickets"]
            ].sum()
            X["econ"] = (a.bowler_runs + 100) / (a.bowler_balls + 75)
            X["wk"] = (a.bowler_wickets + 4) / (a.bowler_balls + 75)
            for c in ["dew", "boundary_m", "career_strike_rate", "career_bat_avg"]:
                X[c] = src.groupby(key)[c].mean()
            X = X.join(pd.get_dummies(src.field_plan).groupby(src[key]).mean())
            X["field"] = src.groupby(key).fielders_out.mean()
            X["count"] = np.log1p(src.groupby(key).size())
            X["early"] = src.groupby(key).over.mean()
            X["speed"] = src.groupby(key).spin.mean()
            X["hit"] = (src.batter_runs.groupby(src[key]).sum() + 100) / (
                src.batter_balls.groupby(src[key]).sum() + 75
            )
            X["bf"] = src.groupby(key).batter_balls.mean()
            X["opp"] = src.groupby(key).wickets.mean()
            features = ["career_economy", "career_bowl_sr"]
        X.columns = X.columns.astype(str)
        X = X.join(residuals[tag]).fillna(0)
        X = X.join(p[features]).fillna(X.mean()).fillna(0)
        X = (X - X.mean()) / X.std().clip(lower=0.001)
        W = w.loc[w.index.str.startswith(tag + "=")].copy()
        W.index = W.index.str.split("=").str[1]
        freq = d[key][:n].value_counts()
        use = X.index.intersection(freq[freq >= 80].index)
        m = Ridge(alpha=42).fit(X.loc[use], W.loc[use])
        pred = (
            pd.DataFrame(m.predict(X), index=X.index).reindex(dst[key]).fillna(0).values
        )
        wt = 35 / (35 + dst[key].map(freq).fillna(0).values)
        adjust += wt[:, None] * pred
        if tag == "bat":
            for k in [0, 1]:
                V = w.loc[
                    w.index.str.startswith("vs=") & w.index.str.endswith(str(k))
                ].copy()
                V.index = V.index.str[3:-1]
                model = Ridge(alpha=85).fit(X.loc[use], V.reindex(use).fillna(0))
                temp = (
                    pd.DataFrame(model.predict(X), index=X.index)
                    .reindex(dst[key])
                    .fillna(0)
                    .values
                )
                adjust += (wt * (dst.spin.values == k))[:, None] * temp
    return adjust


def update(src, dst, w, q, d, n, year, latent):
    # Learn a second multinomial model for visible prior non-wicket balls.
    # Anchor each player's parameters to historical form via approximate posterior precision.
    z = rewind(src)
    if latent:
        z["power"] = z.bat.map(field_signal(pd.concat([d[:n], src])))
    if year < 2026:
        u = src.iloc[z.ix]
        z = (
            z[
                ~pd.DataFrame(
                    dict(
                        match=u.match_id.values,
                        inn=u.innings.values,
                        over=u.over.values,
                        j=z.j.values,
                    )
                )
                .duplicated()
                .values
            ]
            .copy()
            .reset_index(drop=True)
        )
    X = pd.get_dummies(
        z.drop(columns=["bat", "bowl", "side", "ix", "result"]), dtype=float
    )
    X = X.fillna(X.mean())
    X = (X - X.mean()) / X.std().clip(lower=0.1)
    X["new"] = (z.bb < 3).astype(float)
    X["easy"] = (z.pressure < 1).astype(float)
    X["wide"] = (z.wd >= 2).astype(float)
    X["exp"] = z.bb.clip(upper=25) / 25
    X["high"] = z.pressure.clip(1.5, 3)
    X["intercept"] = 1.0
    X = X.to_numpy(dtype=float)
    X = X / np.sqrt((X**2).sum(0) + 50)
    base = np.zeros((len(z), 7))
    params = []
    start = len(X.T)
    for tag, tr, zz, qq in [
        ("bat", d.batter_id[:n], z.bat, dst.batter_id),
        ("bowl", d.bowler_id[:n], z.bowl, dst.bowler_id),
        (
            "vs",
            d.batter_id[:n] + d.spin[:n].astype(str),
            z.bat + z.spin.astype(str),
            dst.batter_id + dst.spin.astype(str),
        ),
    ]:
        W = w[w.index.str.startswith(tag + "=")].copy()
        W.index = W.index.str.split("=").str[1]
        W = W.reindex(W.index.union(pd.Index(zz.unique()), sort=False), fill_value=0.0)
        base += W.reindex(zz).values
        A = W.index.get_indexer(tr)
        B = W.index.get_indexer(zz)
        C = W.index.get_indexer(qq)
        H = np.array(
            [
                [
                    np.bincount(
                        A, weights=q[:n, i] * ((i == j) - q[:n, j]), minlength=len(W)
                    )
                    for j in range(7)
                ]
                for i in range(7)
            ]
        ).transpose(2, 0, 1)
        cov = np.cov(W.values.T) * 1.35 + np.eye(7) * 0.015
        P = H + np.linalg.inv(cov)
        sl = slice(start, start + len(W))
        start += len(W)
        pre = np.linalg.inv(
            np.linalg.cholesky(
                P + np.bincount(B, minlength=len(W))[:, None, None] * np.eye(7) * 0.12
            )
        )
        params.append((sl, B, C, P, pre))
    base = base[:, :6] * 0.95
    onehot = np.eye(6)[z.result]

    def obj(v):
        v = v.reshape(-1, 7)
        g = np.zeros_like(v)
        common = v[: X.shape[1], :6]
        logits = base + X @ common
        penalty = 0.02 * (common**2).sum()
        for sl, B, C, P, L in params:
            b = np.einsum("nji,nj->ni", L, v[sl])
            g[sl] = np.einsum("nij,nj->ni", P, b)
            penalty += (b * g[sl]).sum()
            logits += b[B, :6]
        Q = softmax(logits, axis=1)
        err = Q - onehot
        loss = penalty / 2 - np.log(Q[np.arange(len(z)), z.result]).sum()
        g[: len(X.T), :6] = X.T @ err + 0.02 * common
        for sl, B, C, P, L in params:
            g[sl, :6] += np.array(
                [np.bincount(B, weights=e, minlength=len(P)) for e in err.T]
            ).T
            g[sl] = np.einsum("nij,nj->ni", L, g[sl])
        return loss, g.ravel()

    r = minimize(
        obj,
        np.zeros(start * 7),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 60, "ftol": 1e-8},
    )
    return sum(
        np.einsum("nji,nj->ni", L, r.x.reshape(-1, 7)[sl])[C]
        for sl, B, C, P, L in params
    )


def bowling(src, dst, w, q, d, n, year):
    # For every prior ball the bowler is identifiable, even when a batter has since been dismissed.
    rows = []
    for i, r in enumerate(src.itertuples()):
        left = r.balls_remaining
        points = r.score
        outs = r.wickets
        seq = r.this_over.split() if isinstance(r.this_over, str) else []
        for j in reversed(range(len(seq))):
            tok = seq[j]
            outs -= int(tok == "W")
            left += int(tok != "wd")
            points -= int(tok) if tok.isdigit() else int(tok == "wd")
            rows.append(
                (
                    i,
                    j,
                    left,
                    points,
                    outs,
                    seq[j - 1] if j else "-",
                    seq[:j].count("wd"),
                    int(tok == "W"),
                )
            )
    z = pd.DataFrame(
        rows, columns=["ix", "j", "left", "score", "outs", "prev", "wide", "W"]
    )
    if year < 2026:
        u = src.iloc[z.ix]
        keep = ~pd.DataFrame(
            dict(
                match=u.match_id.values,
                inn=u.innings.values,
                over=u.over.values,
                j=z.j.values,
            )
        ).duplicated()
        z = z[keep].copy().reset_index(drop=True)
    u = src.iloc[z.ix].reset_index(drop=True)
    rate = (u.target - z.score) / z.left
    z["pressure"] = rate.fillna(1.55).clip(1.55, 3)
    z["easy"] = (rate < 1).astype(float)
    z["high"] = (rate > 2.5).astype(float)
    z["late"] = (z.left <= 6).astype(float)
    z["new"] = (z.prev == "W").astype(float)
    z["tail"] = z.outs.clip(lower=5)
    z["extra"] = (z.wide >= 2).astype(float)
    features = pd.concat(
        [
            z.drop(columns=["ix", "W"]),
            u[
                [
                    "b_career_bowl_sr",
                    "b_career_economy",
                    "b_bowl_style",
                    "pitch",
                    "dew",
                    "league",
                    "field_plan",
                    "innings",
                    "boundary_m",
                ]
            ],
        ],
        axis=1,
    )
    X = pd.get_dummies(features, dtype=float)
    X = X.fillna(X.mean())
    X = (X - X.mean()) / X.std().clip(lower=0.1)
    X["bias"] = 1.0
    X = X.to_numpy(float)
    X /= np.sqrt((X**2).sum(0) + 1)
    W = w[w.index.str.startswith("bowl=")].copy()
    W.index = W.index.str[5:]
    ix = W.index.get_indexer(u.bowler_id)
    train = W.index.get_indexer(d.bowler_id[:n])
    H = np.array(
        [
            [
                np.bincount(
                    train, weights=q[:n, i] * ((i == j) - q[:n, j]), minlength=len(W)
                )
                for j in range(7)
            ]
            for i in range(7)
        ]
    ).transpose(2, 0, 1)
    cov = np.cov(W.values.T) * 1.35 + 0.006 * np.eye(7)
    V = np.linalg.inv(H + np.linalg.inv(cov))
    contrast = np.array([-0.33, -0.07, -0.05, -0.12, -0.30, -0.13, 1])
    slope = V @ contrast
    var = slope @ contrast
    offset = 0.83 * (W.values @ contrast)[ix]
    scale = (1 / var + 0.07 * np.bincount(ix, minlength=len(W))) ** -0.5
    y0 = z.W.to_numpy()

    def obj(x):
        a = x[: X.shape[1]]
        b = x[X.shape[1] :]
        L = offset + X @ a + (b * scale)[ix]
        loss = (
            (np.logaddexp(0, L) - L * y0).sum()
            + 0.005 * (a @ a)
            + 0.5 * (b * b * scale**2 / var).sum()
        )
        err = 1 / (1 + np.exp(-L)) - y0
        return (
            loss,
            np.r_[
                X.T @ err + 0.01 * a,
                np.bincount(ix, weights=err, minlength=len(W)) * scale
                + b * scale**2 / var,
            ],
        )

    r = minimize(
        obj,
        np.zeros(X.shape[1] + len(W)),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 100},
    )
    return (slope * (r.x[X.shape[1] :] * scale / var)[:, None])[
        W.index.get_indexer(dst.bowler_id)
    ]


from catboost import CatBoostRegressor


def selection(d, n, y):
    # Estimate how sampling one delivery per innings shifts outcomes.
    length = d[:n].groupby(["match_id", "innings"]).id.transform("size")
    cols = "wickets innings balls_remaining need rate score batter_balls num6 delivery ball career_strike_rate b_career_bowl_sr".split()
    X = d[cols].copy()
    X["label"] = np.r_[y[:n], np.zeros(len(d) - n, dtype=int)]
    X["runs"] = np.array([0, 2, 1, 4, 1, 6, 0])[X.label]
    X["left"] = X.need - X.runs
    X["after"] = X.wickets + (X.label == 6)
    X["extra"] = (X.label == 2).astype(int)
    m = CatBoostRegressor(
        iterations=190,
        learning_rate=0.08,
        depth=5,
        l2_leaf_reg=2,
        random_seed=18,
        allow_writing_files=False,
        verbose=False,
        thread_count=3,
    )
    m.fit(X[:n], 28 / length)
    result = []
    for k, r in enumerate([0, 2, 1, 4, 1, 6, 0]):
        T = X[n:].copy()
        T["label"] = k
        T["runs"] = r
        T["left"] = T.need - r
        T["after"] = T.wickets + int(k == 6)
        T["extra"] = int(k == 2)
        result.append(m.predict(T))
    return np.array(result).T.clip(0.5, 10)


import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax




def stack_features(hist, T, w, L, A, R, B, old_logits):
    def pull(tag, s):
        return w.reindex(tag + "=" + s.astype(str)).fillna(0).values

    bat = pull("bat", T.batter_id)
    bowl = pull("bowl", T.bowler_id)
    vs = pull("vs", T.batter_id + T.spin.astype(str))
    newbat = (T.batter_id.map(hist.batter_id.value_counts()).fillna(0) == 0).to_numpy()[
        :, None
    ]
    newbowl = (
        T.bowler_id.map(hist.bowler_id.value_counts()).fillna(0) == 0
    ).to_numpy()[:, None]

    def center(x):
        return x - x.mean(1, keepdims=True)

    S = 0.96 * (L + 0.9 * A + 0.25 * R + 0.55 * B)
    base = center(0.65 * S + 0.35 * old_logits)
    prob = softmax(base, axis=1)
    features = [
        np.ones(len(T)) * 0.03,
        base * 0.035,
        bat * 0.115,
        bowl * 0.105,
        vs * 0.10,
        A * 0.18,
        R * 0.15,
        B * 0.19,
        (center(S) - center(old_logits)) * 0.18,
        prob * 0.14,
    ]
    for fresh in [newbat, newbowl]:
        features.extend([fresh * 0.09, base * fresh * 0.045, prob * fresh * 0.20])
    features.extend([newbat * A * 0.14, newbowl * A * 0.14])
    for val in [
        T.num0,
        T.num1,
        T.num3,
        T.num4,
        T.num6,
        T.num5,
        T.batter_balls.clip(upper=5),
        T.sr.clip(upper=3),
        T.econ.clip(upper=3),
        T.ball,
        T.wickets,
        T.need.fillna(0).clip(upper=40),
        T.rate.fillna(1.55).clip(upper=3),
        T.batter_runs.clip(upper=30),
    ]:
        features.append(((val - val.mean()) / max(val.std(), 0.1)).values * 0.018)
    return base, np.column_stack(features)


def calibrate(X, offset, truth, penalty=1.0):
    classes = np.eye(7)[truth]

    def objective(u):
        W = u.reshape(-1, 7)
        Q = softmax(offset + X @ W, axis=1)
        return (
            -np.log(Q[np.arange(len(X)), truth]).sum() + 0.5 * penalty * (W * W).sum(),
            (X.T @ (Q - classes) + penalty * W).ravel(),
        )

    return minimize(
        objective,
        np.zeros(X.shape[1] * 7),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 100, "ftol": 1e-10},
    ).x.reshape(-1, 7)


def form_features(t, base):
    # For every prefix, trace who faced each ball and stop updating a dismissed batter.
    def encode(text):
        count = np.zeros((3, 8))
        j = 0
        live = [True, True]
        for tok in reversed(text.split()):
            if tok in ("1", "3"):
                j = 1 - j
            if tok == "W":
                live[j] = False
            if tok == "3":
                count[j if live[j] else 2, 7] += 1
            count[
                j if live[j] else 2,
                {".": 0, "1": 1, "2": 2, "3": 2, "4": 3, "6": 4, "W": 5, "wd": 6}[tok],
            ] += 1
        return count

    seq = t.this_over.fillna("")
    h = np.stack([encode(s) for s in seq.unique()])
    h = h[pd.factorize(seq)[0]]
    s, o, old = h.transpose(1, 0, 2)
    total = s + o + old
    # Previous runs charged to the bowler including extras and threes.
    over_runs = total @ np.array([0, 1, 2, 4, 6, 0, 1, 1])
    bb = t.batter_balls.values
    br = t.batter_runs.values
    bw = t.bowler_balls.values
    conceded = t.bowler_runs.values
    opp = t.non_striker_runs.values
    ob = t.non_striker_balls.values
    left = t.balls_remaining.values
    new = bb < 3
    nr = t.need.fillna(0).values

    def pressure(r):
        return np.clip(r, 1.5, 3.0)

    q = softmax(base, axis=1)
    # Reconstruct the state just before every identifiable earlier ball for the current striker.
    remain = base.copy()
    remain -= (t.fielders_out.values[:, None] - 4.5) * np.array(
        [0, -0.07, 0.06, -0.46, 0.57, -0.11, 0.02]
    )

    def adj(bb, left, nr, mwd, prev):
        vals = (bb < 3)[:, None] * np.array(
            [0.78, -0.15, -0.095, -0.12, -0.1, -0.84, 0.63]
        )
        vals += np.clip(bb, 0, 25)[:, None] * np.array(
            [-0.03, -0.003, 0, 0.02, 0, 0.025, -0.01]
        )
        vals += (pressure(nr / left) - 1.5)[:, None] * np.array(
            [-0.43, -0.36, -0.14, -0.20, -0.78, 0.94, 1.01]
        )
        vals += ((nr > 0) & (nr <= left))[:, None] * np.array(
            [0.15, 0.07, 0, 0.30, 1.34, -1.35, -1.0]
        )
        vals += (mwd >= 2)[:, None] * np.array(
            [0.12, 0.02, -1.05, 0.12, 0.14, 0.12, 0.17]
        )
        vals += (prev == "wd")[:, None] * np.array(
            [-0.31, 0, 1.48, -0.05, -0.28, -0.21, -0.04]
        )
        vals += np.isin(prev, ["4", "6"])[:, None] * np.array(
            [0.5, -0.27, 0.65, -0.08, -0.35, -0.15, -0.30]
        )
        vals += (prev == "W")[:, None] * np.array(
            [0.65, -0.08, -0.04, -0.11, -0.25, -0.08, -0.10]
        )
        return vals

    remain -= adj(bb, left, nr, t.num6.values, t.prev_ball.values)
    pre = t.ball.values - 1
    wides = t.num6.values.copy()
    side = np.zeros(len(t), int)
    alive = np.ones(len(t), dtype=bool)
    bb = bb.copy()
    nr = nr.copy()
    left = left.copy()
    forecasts = np.zeros((len(t), 7))
    l = seq.str.split()
    for j in range(1, int(seq.str.count(" ").max()) + 2):
        tok = l.str[-j].fillna("-").values
        prev = l.str[-j - 1].fillna("-").values
        side ^= np.isin(tok, ["1", "3"]).astype(int)
        alive &= ~((tok == "W") & (side == 0))
        valid = alive & (side == 0) & (tok != "-") & (tok != "W")
        bb -= valid & (tok != "wd")
        left += (tok != "wd") & (tok != "-")
        wides -= tok == "wd"
        nr += np.where(
            t.innings.values == 2,
            pd.Series(tok)
            .map({"1": 1, "2": 2, "3": 3, "4": 4, "6": 6, "wd": 1})
            .fillna(0)
            .values.astype(int),
            0,
        )
        I = np.flatnonzero(valid)
        if not len(I):
            continue
        Q = softmax(remain[I] + adj(bb[I], left[I], nr[I], wides[I], prev[I]), axis=1)
        forecasts[I] += Q
    # current batter survived all prior balls, so use conditional boundary probability
    ns = s[:, :6].sum(1)
    actual = s[:, 3] + s[:, 4]
    expected = forecasts[:, 3] + forecasts[:, 5]
    ex2 = (
        expected
        * ns
        / np.maximum(0.1, forecasts.sum(axis=1) - forecasts[:, 2] - forecasts[:, 6])
    )
    imp = actual - np.minimum(ns, ex2)
    oppbound = o[:, 3] + o[:, 4]
    rr = br - s @ np.array([0, 1, 2, 4, 6, 0, 0, 1])
    bk = conceded - over_runs
    wb = bw - pre
    rem = t.balls_remaining.values
    played = 30 - rem
    rate = t.rate.fillna(1.5).values
    sr = (rr + 6) / (bb.clip(0) + 4)
    eco = (bk + 6) / (wb.clip(0) + 4)
    p0 = q[:, 3] + q[:, 5]
    p1 = q[:, 0] + q[:, 6]
    x = np.column_stack(
        [
            imp,
            actual - expected,
            actual,
            ns,
            ns * p0,
            actual * p0,
            ns * p1,
            s[:, 0],
            s[:, 1],
            s[:, 2],
            s[:, 3],
            s[:, 4],
            s[:, 6],
            oppbound,
            o[:, 0],
            o[:, 1],
            o[:, 6],
            old[:, :7].sum(1),
            sr,
            eco,
            rr,
            bb,
            bk,
            wb,
            br / (t.batter_balls.values + 5),
            (opp + 6) / (ob + 4),
            ob,
            (br + opp) / (ob + t.batter_balls.values + 5),
            (t.score.values - br - opp)
            / (125 - rem - t.batter_balls.values - ob).clip(10),
            (rr - 1.5 * bb) / np.sqrt(3 + bb.clip(0)),
            (bk - 1.5 * wb) / np.sqrt(3 + wb.clip(0)),
            bb <= played - pre,
            wb == 0,
            wb <= played - pre,
            np.maximum(0, played - pre),
            np.clip(bb, 0, 10),
            np.clip(bb - 20, 0, 15),
            sr * (played / 30),
            eco * (played / 30),
            sr * p0,
            sr * p1,
            eco * p0,
            eco * p1,
            t.bowler_wickets.values - t.num5.values,
            t.wickets.values - t.num5.values,
            np.clip(rate, 1.5, 3),
            rate < 1,
            rate == 1,
            rate > 2.5,
            (rate > 1.5) & (rate <= 2.5),
            t.batter_balls.values <= 2,
            t.batter_balls.values == 0,
            rem <= 6,
            rem <= 12,
            rem <= 2,
            np.clip(rate, 1.5, 3) * new,
            np.clip(rate, 1.5, 3) * (rem <= 6),
            t.need.fillna(0).values > 40,
            t.fielders_out.values,
            (t.need.fillna(0).values <= 40) * (t.fielders_out.values - 4.5),
        ]
    )
    return (x - x.mean(0)) / x.std(0).clip(0.02)




def population(d, n, T, year, w):
    # Estimate position, usage and retention in a match-disjoint sample.
    def one(src, dst):
        pieces = []
        for prefix in ["batter", "non_striker"]:
            a = pd.DataFrame(
                {
                    "id": src[prefix + "_id"],
                    "team": src.batting_team,
                    "w": src.wickets,
                    "balls": src[prefix + "_balls"],
                    "runs": src[prefix + "_runs"],
                    "over": src.over,
                    "strike": int(prefix == "batter"),
                    "spin": src.spin,
                    "field": src.fielders_out,
                    "free": src.need.fillna(0) <= 40,
                }
            )
            a["new"] = (a.balls <= 2).astype(float)
            a["entry0"] = a.w - a.new
            a["later"] = (a.over >= 19).astype(float)
            a["early"] = (a.over == 16).astype(float)
            a["wt"] = a.w.clip(upper=7)
            pieces.append(a)
        U = pd.concat(pieces, ignore_index=True)
        U["share"] = 1 / U.groupby("team").id.transform("size")
        g = U.groupby("id")
        X = g[["w", "balls", "new", "later", "early", "strike", "spin", "wt"]].mean()
        X["wdev"] = g.w.std().fillna(0)
        X["min"] = g.w.min()
        X["q"] = g.w.quantile(0.2)
        X["log"] = np.log(g.share.sum() + 0.0008)
        X["overlap"] = np.log((g.later.sum() + 5) / (g.early.sum() + 5))
        X["sr"] = (g.runs.sum() + 110) / (g.balls.sum() + 80)
        X["fraction"] = g.share.sum()
        X["position"] = X.w.groupby(g.team.first()).rank(pct=True)
        X["dev"] = X.w - X.w.groupby(g.team.first()).transform("mean")
        X["field"] = U[U.free & (U.strike == 1)].groupby("id").field.mean().fillna(4.4)
        X["mean_wk"] = (
            src.groupby("batting_team").wickets.mean().reindex(g.team.first()).values
        )
        G = src.groupby("bowler_id")
        J = G[
            [
                "over",
                "wickets",
                "bowler_runs",
                "bowler_balls",
                "bowler_wickets",
                "career_strike_rate",
                "batter_balls",
            ]
        ].mean()
        J["freq"] = np.log(G.size())
        J["wk"] = (G.bowler_wickets.sum() + 6) / (G.bowler_balls.sum() + 120)
        J["eco"] = (G.bowler_runs.sum() + 140) / (G.bowler_balls.sum() + 100)
        J["before"] = (
            src.bowler_runs
            - 4 * src.num3
            - 6 * src.num4
            - src.num1
            - 2 * src.num2
            - src.num6
        ).groupby(src.bowler_id).sum() / (
            G.bowler_balls.sum() - G.ball.sum() + G.size() + 30
        )
        X = X.fillna(X.mean())
        J = J.fillna(J.mean())
        out = []
        for tbl, col in [(X, "batter_id"), (J, "bowler_id")]:
            f = (tbl - tbl.mean()) / tbl.std().clip(lower=0.001)
            out.append(f.reindex(dst[col]).fillna(0).values)
        return np.column_stack(out)

    half = T.match_id.isin(T.match_id.unique()[::2]).values
    if year == 2026:
        A = one(T, T)
    else:
        a = one(T[~half], T[half])
        b = one(T[half], T[~half])
        A = np.zeros((len(T), a.shape[1]))
        A[half] = a
        A[~half] = b
    bat = w.reindex("bat=" + T.batter_id).values
    bowl = w.reindex("bowl=" + T.bowler_id).values
    vs = w.reindex("vs=" + T.batter_id + T.spin.astype(str)).values
    B = pd.get_dummies(T[["role", "bat_hand"]], dtype=float).values
    vals = T[
        ["career_strike_rate", "career_bat_avg", "b_career_economy", "b_career_bowl_sr"]
    ].values
    A = np.column_stack([A, B, vals, bat, bowl, vs])
    A = np.nan_to_num(
        (A - np.nanmean(A, axis=0)) / np.nanstd(A, axis=0).clip(0.005)
    ).clip(-4, 4)
    exposure = T.batter_id.map(d[:n].batter_id.value_counts()).fillna(0).values
    bx = T.bowler_id.map(d[:n].bowler_id.value_counts()).fillna(0).values
    return np.column_stack(
        [
            A,
            A[:, :17] * np.sqrt(35 / (35 + exposure[:, None])),
            A[:, 17:28] * np.sqrt(35 / (35 + bx[:, None])),
            np.log1p(exposure) / 2,
            np.log1p(bx) / 2,
        ]
    )


def season_strength(hist, T, w, yr):
    def one(src, dst):
        z = rewind(src)
        if yr < 2026:
            u = src.iloc[z.ix]
            z = (
                z[
                    ~pd.DataFrame(
                        dict(
                            match=u.match_id.values,
                            inn=u.innings.values,
                            over=u.over.values,
                            j=z.j.values,
                        )
                    )
                    .duplicated()
                    .values
                ]
                .copy()
                .reset_index(drop=True)
            )
        z["power"] = z.bat.map(field_signal(pd.concat([hist, src])))
        z["new"] = 1.0 * (z.bb < 3)
        z["easy"] = 1.0 * (z.pressure <= 1.0)
        z["wide"] = 1.0 * (z.wd >= 2)
        z["exp"] = z.bb.clip(upper=25) / 25
        z["attack"] = z.pressure.clip(1.5, 3)
        z["prev"] = z.prev.replace({"4": "6", "2": "1", "3": "1"})
        z["bhd"] = z.hand + z["style"]
        z["wetspin"] = z.dew * z.spin
        z["spintrack"] = z.pitch + z.spin.astype(str)
        X = pd.get_dummies(
            z.drop(columns=["bat", "bowl", "side", "ix", "result"]), dtype=float
        )
        X = X.fillna(X.mean())
        X = (X - X.mean()) / X.std().clip(lower=0.1)
        X["bias"] = 1.0
        X = X.to_numpy(float)
        bat = w.reindex("bat=" + z.bat).fillna(0).values[:, :6]
        bowl = w.reindex("bowl=" + z.bowl).fillna(0).values[:, :6]
        vs = w.reindex("vs=" + z.bat + z.spin.astype(str)).fillna(0).values[:, :6]
        # Use historical batter, bowler and style effects as a joint offset.
        offset = 0.93 * (bat + bowl + vs)

        def estimate(X, offset, y):
            votes = np.eye(6)[y]

            def step(u):
                M = u.reshape(-1, 6)
                Q = softmax(offset + X @ M, axis=1)
                return (
                    -np.log(Q[np.arange(len(X)), y]).sum() + 20 * (M * M).sum(),
                    (X.T @ (Q - votes) + 40 * M).ravel(),
                )

            v = minimize(
                step,
                np.zeros(X.shape[1] * 6),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 70, "ftol": 1e-9},
            ).x
            return softmax(offset + X @ v.reshape(-1, 6), axis=1)

        q = estimate(X, offset, z.result.values)
        e = np.eye(6)[z.result] - q

        # Standardize excess hits against the relevant opposition. Only prior deliveries enter.
        units = []
        for ix, sel, histkey in [
            (z.bat, dst.batter_id, hist.batter_id),
            (z.bowl, dst.bowler_id, hist.bowler_id),
            (
                z.bat + z.spin.astype(str),
                dst.batter_id + dst.spin.astype(str),
                hist.batter_id + hist.spin.astype(str),
            ),
        ]:
            j, I = pd.factorize(ix)
            n = np.bincount(j)

            def tsum(values):
                return np.array(
                    [np.bincount(j, weights=c, minlength=len(n)) for c in values.T]
                ).T

            R = tsum(e)
            H = tsum(q * (1 - q))
            exp = histkey.value_counts().reindex(I, fill_value=0).to_numpy()[:, None]
            delta = R / (H + 3 + exp * 0.015)
            units.append(pd.DataFrame(delta, index=I).reindex(sel).fillna(0).values)
        return np.column_stack(units)

    half = T.match_id.isin(T.match_id.unique()[::2]).values
    if yr == 2026:
        return one(T, T)
    a = one(T[~half], T[half])
    b = one(T[half], T[~half])
    u = np.empty((len(T), a.shape[1]))
    u[half] = a
    u[~half] = b
    return u


def standardize(a):
    return np.nan_to_num(
        (a - np.nanmean(a, 0)) / np.maximum(0.001, np.nanstd(a, 0))
    ).clip(-4, 4)


def newton_update(X, L, Z, pen):
    # one Newton step for a small update
    q = softmax(L, axis=1)
    r = X.T @ (np.eye(7)[Z] - q)
    K = X.shape[1]
    H = np.eye(7 * K) * pen
    for i in range(7):
        for j in range(0, i + 1):
            row = X.T @ (X * (q[:, i] * ((i == j) - q[:, j]))[:, None])
            H[i::7, j::7] += row
            if i != j:
                H[j::7, i::7] += row.T
    return np.linalg.solve(H, r.ravel()).reshape(-1, 7)


from catboost import CatBoostClassifier, Pool
from scipy.special import logit


def specialist_features(t, b, x):
    f = t[
        "temperature_c humidity score wickets balls_remaining delivery batter_runs batter_balls bowler_runs bowler_balls bowler_wickets non_striker_runs non_striker_balls fielders_out innings spin career_strike_rate career_bat_avg b_career_economy b_career_bowl_sr boundary_m altitude_m dew num0 num1 num2 num3 num4 num5 num6 need rate sr econ".split()
    ].copy()
    f["rr"] = t.rate.clip(1.5, 3)
    f["prev"] = t.prev_ball.map(
        {".": 0, "1": 1, "2": 2, "3": 2, "4": 4, "6": 6, "W": -1, "wd": -2}
    )
    for col in ["pitch", "field_plan", "b_bowl_style", "role", "bat_hand", "league"]:
        f[col] = pd.Categorical(t[col], categories=sorted(data[col].unique())).codes
    # The V4 stack stores player effects and adjustments in columns 8..56,
    # 60 form features starting at 122, then 30 player usage summaries and two final counts.
    return np.column_stack(
        [
            f.fillna(-5).values,
            b,
            softmax(b, axis=1),
            x[:, 8:57],
            x[:, 122:212],
            x[:, -2:],
        ]
    ).astype("float32")


def rare_correction(train, test, off, z):
    probs = softmax(off, axis=1)
    delta = np.zeros((len(test), 7))
    for label in ["double", "extra", "wicket"]:
        k = labels.tolist().index(label)
        pool = Pool(train, (z == k).astype(int), baseline=logit(probs[:, k]))
        for seed in [196, 623]:
            m = CatBoostClassifier(
                iterations=125,
                learning_rate=0.06,
                depth=4,
                random_seed=seed,
                random_strength=0.5,
                l2_leaf_reg=12,
                border_count=64,
                thread_count=3,
                allow_writing_files=False,
                verbose=False,
                loss_function="Logloss",
            )
            m.fit(pool)
            # Passing raw test features yields the increment over the training offset.
            delta[:, k] += (
                m.predict(test, prediction_type="RawFormulaVal", thread_count=2) / 2
            )
    return delta * 0.5


def new_player(t, hist):
    return (
        ~t.batter_id.isin(hist.batter_id) | ~t.bowler_id.isin(hist.bowler_id)
    ).to_numpy()




def trajectory(df, year, sd=0.21):
    # Integrate a player's long-run propensity and personal trend under binomial probit field selection.
    D = df[df.need.fillna(0) <= 40]
    G = D.groupby(["batter_id", "season"]).fielders_out
    idx = pd.Index(p.index)
    pop = G.size().unstack().reindex(idx).fillna(0).values
    pos = (G.sum() - 4 * G.size()).unstack().reindex(idx).fillna(0).values
    ns = pop.sum(1)
    y = G.size().unstack().columns.values
    times = y - 2023.0
    x = np.column_stack(
        [
            np.ones(len(idx)),
            (p.career_strike_rate - 130) / 25,
            (p.career_bat_avg - 25) / 12,
            p.role.map({"bat": 1, "wk": 1, "ar": 0, "bowl": -1}),
        ]
    )
    intercept = np.linspace(-5.2, 5.2, 105)
    slope = np.linspace(-0.86, 0.86, 37)
    m, d = np.meshgrid(intercept, slope)
    off = m.ravel()
    sl = d.ravel()
    X = off[None, :] + times[:, None] * sl[None, :]
    ll = pos @ log_ndtr(X) + (pop - pos) @ log_ndtr(-X)
    # Initial latent skill prior trained from observed fields
    initial = field_signal(df).reindex(idx).values
    good = ns > 4
    fit = x @ np.linalg.lstsq(x[good], initial[good], rcond=None)[0]
    var = max(0.25, np.square(initial[good] - fit[good]).mean())
    l = ll - 0.5 * (off[None, :] - fit[:, None]) ** 2 / var - 0.5 * (sl / sd) ** 2
    w = softmax(l, axis=1)
    v = w @ sl
    a = w @ off
    pred = a + (year - 2023.0) * v
    return pd.DataFrame(dict(base=a, velocity=v, var=w @ (sl**2) - v**2), index=idx)


from scipy.special import ndtr


def prefix_rows(src, yr):
    z = rewind(src)
    if yr < 2026:
        a = src.iloc[z.ix]
        keep = (
            ~pd.DataFrame(
                dict(
                    match=a.match_id.values,
                    inn=a.innings.values,
                    over=a.over.values,
                    j=z.j.values,
                )
            )
            .duplicated()
            .values
        )
        z = z.loc[keep].reset_index(drop=True)
    u = src.iloc[z.ix].copy().reset_index(drop=True)
    u["label"] = labels[z.result.to_numpy()]
    u["batter_id"] = z.bat
    for col in ["role", "bat_hand", "career_strike_rate", "career_bat_avg"]:
        u[col] = z.bat.map(p[col])
    u["batter_balls"] = z.bb
    u["batter_runs"] = z.br
    u["sr"] = z.sr
    u["bowler_balls"] -= z.left - u.balls_remaining
    u["bowler_runs"] -= u.score - z.points
    u["score"] = z.points
    u["balls_remaining"] = z.left
    u["need"] = u.target - u.score
    u["rate"] = u.need / u.balls_remaining
    u["econ"] = u.bowler_runs / u.bowler_balls.clip(lower=1)
    u["prev_ball"] = z.prev
    u["delivery"] = z.j + 1
    u["ball"] = z.j + 1 - z.wd
    u["this_over"] = [" ".join(st.split()[:j]) for st, j in zip(u.this_over, z.j)]
    u["lag2"] = u.this_over.str.split().str[-2].fillna("-")
    for k, token in enumerate([r"\.", "1", "2", "4", "6", "W", "wd"]):
        u["num" + str(k)] = u.this_over.str.count(token)
    u["fielders_out"] = 4
    return u


def over_counts(seq):
    def make(s):
        a = [0] * 4
        who = 0
        for token in reversed(s.split()):
            if token == "W":
                break
            if token in ("1", "3"):
                who = 1 - who
            if token in ("6", "4"):
                a[who] += 1
            if who == 0:
                a[2] += token == "."
                a[3] += token != "wd"
        return a

    ids, u = pd.factorize(seq.fillna(""))
    return np.array([make(s) for s in u])[ids].T


def joint_predict(hist, src, dst, yr):
    u = prefix_rows(src, yr)
    hlen = len(hist)
    n = hlen + len(u)
    t = pd.concat([hist, u, dst], ignore_index=True)
    tr = trajectory(pd.concat([hist, src]), yr)
    vel = t.batter_id.map(tr.velocity)
    height = t.batter_id.map(tr.base)
    t["is_aux"] = ((t.index >= hlen) & (t.index < n)).astype(int)
    time = t.season - 2023
    t["latent_power"] = height
    t["season_swing"] = vel * time
    t["power_contrast"] = vel
    t["expected_out"] = t.fielders_out.astype(float) - 4
    approx = ndtr((height + vel * time).values[hlen:n])
    t.loc[hlen : n - 1, "expected_out"] = np.where(u.need.fillna(0) > 40, 1.0, approx)
    t["reset"] = np.minimum(t.batter_balls, 3)
    own, part, empty, played = over_counts(t.this_over)
    t["own_bound"] = own
    t["part_bound"] = part
    t["own_dot"] = empty
    t["stay"] = played
    t["fresh_bound"] = own * (t.batter_balls <= 6)
    t["prev_wide"] = (t.prev_ball == "wd").astype(float) * (t.num6 > 1)
    t["prev_bdy"] = t.prev_ball.isin(["4", "6"]).astype(float) * (t.num4 + t.num3 > 1)
    t["demand"] = t.rate.fillna(1.5).clip(1.5, 3)
    y = pd.Categorical(t.label, categories=labels).codes.astype(int)
    offset = t.season_swing.to_numpy()[:, None] * np.array(
        [-0.4, -0.15, -0.15, 0.43, -0.22, 0.65, -0.16]
    )
    joint = fit(t, n, y, np.eye(7)[y[:n]], True, 155, offset, hlen)
    stats = tr.reindex(dst.batter_id)[["velocity", "var"]].values
    return joint, stats


def joint_year(yr, prior):
    hist = data[data.season < yr]
    t = data[data.season == yr]
    half = t.match_id.isin(t.match_id.unique()[::2]).values
    res = np.zeros((len(t), 7))
    stats = np.zeros((len(t), 2))
    for mask in ([half, ~half] if yr < 2026 else [np.ones(len(t), bool)]):
        src = t[~mask] if yr < 2026 else t
        res[mask], stats[mask] = joint_predict(hist, src, t[mask], yr)
    return res, project_form(hist, t, prior, yr, stats)


def end_weights(history, t):
    # Mean inclusion weight conditional on each hypothetical result.
    length = history.groupby(["match_id", "innings"]).id.transform("size").values
    y = pd.Categorical(history.label, categories=labels).codes.astype(int)

    def table(a, k):
        k = np.broadcast_to(k, (len(a),))
        runs = np.array([0, 2, 1, 4, 1, 6, 0])[k]
        wkt = (k == 6).astype(int)
        wide = (k == 2).astype(int)
        remaining = a.balls_remaining - 1 + wide
        need = a.need - runs
        wickets = a.wickets + wkt
        end = (remaining == 0) | (wickets >= 10) | (need <= 0)
        elapsed = 31 - a.balls_remaining + a.num6
        # An earlier over may have contained extra deliveries.
        expected_elapsed = elapsed + 0.26 * (a.over - 16)
        X = pd.DataFrame(
            dict(
                remaining=remaining,
                wickets=wickets,
                need=need.fillna(160),
                rate=need.fillna(160) / remaining.clip(lower=1),
                batter_balls=a.batter_balls,
                non_striker_balls=a.non_striker_balls,
                score=a.score + runs,
                avg=a.career_bat_avg,
                sr=a.career_strike_rate,
                bowl=a.b_career_bowl_sr,
                attack=a.b_career_economy,
                striker=(runs == 1) & (wide == 0),
                field=a.fielders_out,
                dew=a.dew,
                ball=a.ball,
                extra=a.num6 + wide,
                elapsed=elapsed,
                innings=a.innings,
                wide=wide,
                wkt=wkt,
                new=(a.batter_balls + 1 - wide) * (1 - wkt),
                end=end.astype(int),
            )
        )
        return X, end.values, expected_elapsed.values

    X, E, T = table(history, y)
    m = CatBoostRegressor(
        loss_function="Poisson",
        iterations=230,
        learning_rate=0.066,
        depth=5,
        l2_leaf_reg=3,
        thread_count=2,
        random_seed=191,
        verbose=False,
        allow_writing_files=False,
    )
    m.fit(X[~E], (28 / length)[~E])
    out = []
    for k in range(7):
        x, e, count = table(t, k)
        est = m.predict(x, prediction_type="Exponent", thread_count=2)
        out.append(np.where(e, 28 / count, est))
    return np.log(np.stack(out, 1).clip(0.45, 28))


def project_form(hist, t, prior, yr, stats):
    # Refine the slope from field placement with the direction of historical scoring errors.
    group, idx = pd.factorize(hist.batter_id)
    past = hist.season.to_numpy()
    count = np.bincount(group)
    mean_year = np.bincount(group, weights=past) / count
    gap = past - mean_year[group]
    y = pd.Categorical(hist.label, categories=labels).codes.astype(int)
    axis = np.array([-0.40, -0.15, -0.15, 0.43, -0.22, 0.65, -0.16])
    expected = prior @ axis
    G = np.bincount(group, weights=gap * (axis[y] - expected))
    I = np.bincount(group, weights=gap**2 * (prior @ (axis**2) - expected**2))
    agg = (
        pd.DataFrame(
            dict(score=G, information=I, age=yr - mean_year, balls=count), index=idx
        )
        .reindex(t.batter_id)
        .fillna(0.0)
    )
    v, var = stats.T
    speed = (v + var * agg.score.values) / (1 + var * agg.information.values)
    reliability = agg.balls.values / (agg.balls.values + 35)
    # The trend has more information when more historical seasons are available.
    trust = {2024: 0.42, 2025: 0.76, 2026: 0.89}[yr]
    return (reliability * agg.age.values * speed)[:, None] * axis * trust


def centered(logits):
    return logits - logits.mean(axis=1, keepdims=True)


def usage_prior(hist, source):
    # Estimate long-run bowling selection from scheduled overs, accounting for different coverage by year and team.
    rates = []
    for x in [hist[hist.delivery == 1], source]:
        freq = x.groupby(["season", "batting_team", "bowler_id"]).size()
        parent = freq.groupby(level=[0, 1])
        rel = np.log((freq + 1.0) / (parent.transform("mean") + 1.0))
        rel = rel / rel.groupby(level=0).transform("std").clip(lower=0.1)
        rates.append(pd.DataFrame(dict(v=rel, wt=np.sqrt(freq))).reset_index())
    a = pd.concat(rates)
    return (a.v * a.wt).groupby(a.bowler_id).sum() / a.groupby("bowler_id").wt.sum()




def mixed_matrix(t, n, hist, src, tr):
    nrow = len(t)
    common = []
    coeff = []

    def cat(s, sd=0.45):
        if isinstance(s, str):
            s = t[s]
        ix, vals = pd.factorize(s, use_na_sentinel=False)
        common.append(
            sparse.csr_matrix(
                (np.ones(nrow), ix, np.arange(nrow + 1)), shape=(nrow, len(vals))
            )
        )
        coeff.extend([sd] * len(vals))

    def num(s, sd=0.3):
        if isinstance(s, str):
            s = t[s]
        v = np.asarray(s, dtype=float)
        v = np.nan_to_num((v - np.nanmean(v[:n])) / max(0.01, np.nanstd(v[:n]))).clip(
            -8, 8
        )
        common.append(sparse.csr_matrix(v[:, None]))
        coeff.append(sd)

    def flag(s, sd):
        common.append(sparse.csr_matrix(np.asarray(s, dtype=float)[:, None]))
        coeff.append(sd)

    flag(np.ones(nrow), 2.0)
    for name in [
        "field_plan",
        "pitch",
        "dew",
        "innings",
        "bat_hand",
        "role",
        "b_bowl_style",
    ]:
        cat(name, 0.40 if name not in ["role", "bat_hand", "b_bowl_style"] else 0.11)
    cat(t.bat_hand + t.b_bowl_style, 0.15)
    cat(t.pitch + t.spin.astype(str), 0.27)
    cat(t.dew * 2 + t.spin, 0.28)
    cat(t.field_plan + (t.fielders_out == 5).astype(str), 0.035)
    flag(t.expected_out, 0.6)
    for c in [
        "career_strike_rate",
        "career_bat_avg",
        "b_career_economy",
        "b_career_bowl_sr",
        "boundary_m",
        "altitude_m",
    ]:
        num(c, 0.85)
    num(t.batter_id.map(tr.base), 1.6)
    num(t.batter_id.map(tr.velocity), 0.065)
    num(t.bowler_id.map(usage_prior(hist, src)), 0.23)
    num(
        t.fielders_out.where(t.need.fillna(0) <= 40, 4.5).where(t.is_aux == 0, 4.5),
        0.025,
    )
    num(t.balls_remaining, 0.18)
    cat("over", 0.05)
    cat("ball", 0.023)
    cat("innings", 0.25)
    num("wickets", 0.08)
    flag(t.batter_balls < 3, 0.86)
    flag(t.batter_balls == 0, 0.07)
    num(t.batter_balls.clip(0, 25), 0.48)
    num(t.batter_balls.clip(0, 12), 0.21)
    num(t.batter_runs.clip(0, 55), 0.07)
    num(t.sr.clip(0, 4), 0.12)
    num(t.econ.clip(0, 4), 0.10)
    num(t.bowler_runs.clip(0, 42), 0.06)
    cat(t.prev_ball.replace({"6": "4", "1": ".", "2": ".", "3": "."}), 0.65)
    flag(t.num6 >= 2, 0.60)
    flag(t.num6 == 1, 0.13)
    flag(t.prev_ball.isin(["4", "6"]) * (t.num3 + t.num4 > 1), 0.07)
    flag(t.num3 + t.num4 >= 2, 0.12)
    num((t.num3 + t.num4).clip(upper=4), 0.14)
    num(t.own_bound, 0.17)
    num(t.own_dot, 0.09)
    num(t.stay, 0.12)
    num(t.part_bound, 0.055)
    num(t.own_bound * t.batter_balls.le(6), 0.085)
    num(t.rate.fillna(1.5).clip(1.5, 3), 0.9)
    num(t.rate.fillna(1.5).clip(0, 3.5), 0.15)
    flag(t.rate > 2.5, 0.45)
    flag(t.rate < 1, 0.6)
    flag(t.rate <= 1, 0.8)
    flag(t.rate < 1.05, 0.3)
    flag(t.rate > 1.5, 0.1)
    flag((t.rate > 2.5) & (t.batter_balls < 3), 0.12)
    num(t.rate.fillna(1.5).clip(1.50, 3) * t.batter_balls.clip(upper=18), 0.23)
    num(t.rate.fillna(1.5).clip(0, 3.5) * (t.balls_remaining <= 6), 0.14)
    flag(t.is_aux, 0.22)
    flag(t.is_aux * t.expected_out, 0.08)
    flag(t.is_aux * (t.rate.fillna(1.5).clip(1.5, 3) - 1.5), 0.09)
    flag(t.is_aux * t.batter_balls.clip(0, 15), 0.008)
    return sparse.hstack(common, format="csr"), np.array(coeff)


def random_design(t, tr, n):
    # The same batter can have markedly different tendencies against pace and spin.
    batting = np.array(
        [
            [-0.417, 0.464, -0.057, -0.282, 0.605, -0.11, -0.203],
            [0.26, -0.012, 0.032, -0.434, -0.012, 0.32, -0.154],
            [0.19, 0.017, 0.059, 0.09, 0.02, -0.12, -0.256],
            [0.08, 0, 0.012, -0.06, 0.01, -0.095, 0.053],
        ]
    )
    bowling = np.array(
        [
            [-0.185, 0.08, -0.88, 0.245, 0.106, 0.314, 0.32],
            [-0.48, -0.02, 0.226, 0.185, -0.019, 0.26, -0.152],
            [-0.168, -0.135, 0.12, -0.08, -0.133, -0.09, 0.486],
        ]
    )
    type_axis = np.array([-0.012, -0.016, -0.035, 0.35, -0.04, 0.40, -0.647])
    power = np.array([-0.40, -0.15, -0.15, 0.43, -0.22, 0.65, -0.16])
    age = t.season.to_numpy() - 2023
    slope = t.batter_id.map(tr.velocity).to_numpy()
    std = np.sqrt(t.batter_id.map(tr["var"]).to_numpy())
    b, ba = pd.factorize(t.batter_id)
    r, bo = pd.factorize(t.bowler_id)
    spin = t.spin.values
    base = age[:, None] * slope[:, None] * power
    groups = []

    def block(idx, k, x, factors, noise=0.0):
        v = np.broadcast_to(np.asarray(x, float), len(idx))
        N = np.bincount(idx[:n], weights=v[:n] ** 2, minlength=k)
        C = np.atleast_2d(factors)
        cov = C.T @ C + noise**2 * np.eye(7)
        U, E = np.linalg.eigh(cov)
        # Whiten the regularizer and approximate diagonal of the data Hessian.
        C = E * (np.sqrt(U.clip(0)))
        pre = 1 / np.sqrt(1 + 0.105 * N[:, None] * U.clip(0))
        groups.append((idx, k, v, C, pre))

    block(b, len(ba), 1, batting, 0.04)
    block(r, len(bo), 1, bowling, 0.035)
    block(b, len(ba), np.where(spin == 1, 0.95, -0.64), type_axis)
    block(b, len(ba), 1, type_axis * 0.63)
    block(b, len(ba), age * std, power)
    return base, groups


def mixed_fit(t, n, hlen, hist, src, tr, iterations=97):
    X, sc = mixed_matrix(t, n, hist, src, tr)
    m = len(sc)
    y = pd.Categorical(t.label[:n], categories=labels).codes
    G = np.eye(7)[y]
    scale = 1 / np.sqrt(1 / sc**2 + 0.11 * np.asarray(X[:n].power(2).sum(0)).ravel())
    X = X.multiply(scale).tocsr()
    reg = (scale / sc) ** 2
    offset, groups = random_design(t, tr, n)
    blocks = [X]
    sizes = [m]
    for idx, k, v, C, pre in groups:
        blocks.append(
            sparse.csr_matrix((v, idx, np.arange(len(t) + 1)), shape=(len(t), k))
        )
        sizes.append(k)
    matrix = sparse.hstack(blocks, format="csr")
    A = matrix[:n]
    B = A.T.tocsr()
    slices = [slice(i, i + l) for i, l in zip(np.cumsum(sizes)[:-1], sizes[1:])]

    def project(x):
        x = x.reshape(-1, 7)
        w = x.copy()
        for (_, k, v, C, pre), sl in zip(groups, slices):
            w[sl] = (x[sl] * pre) @ C.T
        return w

    def objective(x):
        w = project(x)
        a = x.reshape(-1, 7)
        g = a.copy()
        g[:m] *= reg[:, None]
        for (_, k, v, C, pre), sl in zip(groups, slices):
            g[sl] *= pre**2
        score = A @ w + offset[:n]
        score[hlen:, 6] = -100.0
        q = softmax(score, axis=1)
        loss = 0.5 * (a * g).sum() - np.log(q[np.arange(n), y]).sum()
        grad = B @ (q - G)
        for (_, k, v, C, pre), sl in zip(groups, slices):
            grad[sl] = (grad[sl] @ C) * pre
        return loss, (g + grad).ravel()

    r = minimize(
        objective,
        np.zeros(matrix.shape[1] * 7),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=iterations, ftol=1e-10),
    )
    print("mixed", r.nit, len(t), r.fun / n)
    return matrix[n:] @ project(r.x) + offset[n:]


def bayes_fold(yr, hist, src, dst):
    u = prefix_rows(src, yr)
    hlen = len(hist)
    n = hlen + len(u)
    t = pd.concat([hist, u, dst], ignore_index=True)
    tr = trajectory(pd.concat([hist, src]), yr)
    t["is_aux"] = ((t.index >= hlen) & (t.index < n)).astype(int)
    t["expected_out"] = t.fielders_out.astype(float) - 4
    approx = ndtr(u.batter_id.map(tr.base) + (yr - 2023) * u.batter_id.map(tr.velocity))
    t.loc[hlen : n - 1, "expected_out"] = np.where(u.need.fillna(0) > 40, 1.0, approx)
    t["own_bound"], t["part_bound"], t["own_dot"], t["stay"] = over_counts(t.this_over)
    return mixed_fit(t, n, hlen, hist, src, tr)


def bayes_year(yr):
    hist = data[data.season < yr]
    target = data[data.season == yr]
    half = target.match_id.isin(target.match_id.unique()[::2]).values
    result = np.zeros((len(target), 7))
    for mask in ([half, ~half] if yr < 2026 else [np.ones(len(target), bool)]):
        src = target[~mask] if yr < 2026 else target
        result[mask] = bayes_fold(yr, hist, src, target[mask])
    return centered(result)




def next_adjustment(yr, prior, adaptation, wickets):
    t = data[data.season == yr]
    hist = data[data.season < yr]
    J, D = joint_year(yr, prior[: len(hist)])
    J = centered(J)
    old = centered(np.log(prior[len(hist) :]))
    # Blend log probabilities for established players. For new players retain the V5 correction and replace part of the player update.
    returning = 0.7 * D + 0.3 * (0.97 * J + 0.5 * wickets)
    unseen = 0.48 * (J - old - 0.90 * adaptation)
    inclusion = end_weights(hist, t)
    return returning, unseen, inclusion, J, bayes_year(yr)


def season(year):
    # Separate model environment per year. Each process holds just one season split.
    d = data[data.season <= year].copy()
    n = int((d.season < year).sum())
    y = pd.Categorical(d.label, categories=labels).codes.astype(int)
    Y = np.eye(7)[y[:n]]
    t = d.iloc[n:].copy()
    power_features_local(d, n, year)
    half = t.match_id.isin(t.match_id.unique()[::2]).values

    def adaptations(q, w, latent):
        A = np.zeros_like(q[n:])
        R = A.copy()
        B = A.copy()
        parts = [half, ~half] if year < 2026 else [np.ones(len(t), bool)]
        for j in parts:
            src = t[~j] if year < 2026 else t
            A[j] = update(src, t[j], w, q, d, n, year, latent)
            R[j] = history(src, t[j], w, d, n)
            if latent:
                B[j] = bowling(src, t[j], w, q, d, n, year)
        return A, R, B

    q, w = fit(d, n, y, Y, False, 120)
    A, R, _ = adaptations(q, w, False)
    old = 0.975 * (np.log(q[n:]) + 0.8 * A + 0.4 * R)
    q, w = fit(d, n, y, Y, True, 160)
    A, R, B = adaptations(q, w, True)
    base, X = stack_features(d.iloc[:n], t, w, np.log(q[n:]), A, R, B, old)
    sel = np.log(selection(d, n, y))
    F = form_features(t, base)
    P = population(d, n, t, year, w)
    # Scale each block separately so calibration shrinks the noisier player summaries.
    full = np.column_stack([X, 0.05 * F, 0.032 * P])
    assert np.isfinite(full).all()
    strength = standardize(season_strength(d.iloc[:n], t, w, year))
    assert X.shape[1] == 122 and np.isfinite(strength).all()
    extra = next_adjustment(year, q, A, B) if year > 2023 else None
    return base, full, y[n:], sel, strength, extra, q[:n].copy()


from scipy.special import expit


def combine_v7(rows, v6, selection_term, original_joint, mixed_joint):
    """Calibrate the probability of inclusion, then blend two estimates of player effects."""
    chase = (rows.innings.to_numpy() == 2)[:, None]
    base = softmax(np.log(v6) + 0.40 * chase * selection_term, axis=1)
    alt = softmax(
        np.log(base) + centered(mixed_joint) - centered(original_joint), axis=1
    )
    # dot, double, extra, four, single, six, wicket
    # Empirical weights are fixed at prediction time.
    weights = np.array([0.37, 0.98, 0.62, 0.40, 0.35, 0.25, 0.45])
    odds = logit(base) + weights * (logit(alt) - logit(base))
    r = expit(odds)
    # Keep the V6 distribution for teams setting a target.
    return np.where(chase, r / r.sum(1, keepdims=True), v6)


def output_v7(rows, v5, v6, v7, name="SuperOver-V7.csv"):
    ids = read("test").id
    predictions = [decision(p) for p in (v5, v6, v7)]
    for p in (v5, v6, v7):
        assert np.isfinite(p).all() and np.allclose(p.sum(1), 1)
    frame = pd.DataFrame({"id": rows.id.to_numpy(), "label": labels[predictions[2]]})
    assert frame.shape == (30000, 2) and frame.id.equals(ids) and frame.id.is_unique
    assert not frame.isna().any().any() and set(frame.label) == set(labels)
    frame.to_csv(name, index=False, lineterminator="\n")
    print(
        "Changes from V5 and V6",
        *((a != predictions[2]).sum() for a in predictions[:2])
    )
    print(frame.label.value_counts())
    import hashlib

    print("SHA-256", hashlib.sha256(Path(name).read_bytes()).hexdigest())
    return frame




def run_seven(workers=1):
    from joblib import Parallel, delayed
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        folds = Parallel(n_jobs=workers, backend="loky", verbose=10)(
            delayed(season)(year) for year in [2023, 2024, 2025, 2026]
        )
        G = [
            specialist_features(data.loc[data.season == 2023 + i], f[0], f[1])
            for i, f in enumerate(folds)
        ]
        results = {}
        for index in [1, 2, 3]:
            year = index + 2023
            base, X, z, sel, strength, extra, historical_q = folds[index]
            train_base, train_X, train_z, train_strength = [
                np.concatenate([item[k] for item in folds[:index]])
                for k in [0, 1, 2, 4]
            ]
            W = calibrate(train_X, train_base, train_z, penalty=10.0)
            offset = train_base + train_X @ W
            logits = base + X @ W + 0.5 * sel
            rare = rare_correction(np.concatenate(G[:index]), G[index], offset, train_z)
            adjusted = strength @ newton_update(
                train_strength, offset, train_z, 12000.0
            )
            rows = data.loc[data.season == year]
            cold = new_player(rows, data.loc[data.season < year])
            change = np.where(cold[:, None], adjusted, rare)
            prob = softmax(logits + change, axis=1)
            returning, unseen, inclusion, original_joint, mixed_joint = extra
            full = centered(np.log(prob) - 0.5 * sel)
            delta = np.where(cold[:, None], unseen, returning - 0.30 * full)
            result = softmax(np.log(prob) + delta + 0.5 * (inclusion - sel), axis=1)
            seven = combine_v7(rows, result, inclusion, original_joint, mixed_joint)
            results[year] = (prob, result, seven)
            for p in results[year]:
                assert np.isfinite(p).all() and np.allclose(p.sum(1), 1)
            if year == 2026:
                submission = output_v7(rows, *results[year])
            else:
                print(
                    year,
                    "all-delivery macro-F1",
                    [
                        round(f1_score(z, decision(p), average="macro"), 6)
                        for p in results[year]
                    ],
                )
    return submission, results, {2023+i: f[5][3] for i,f in enumerate(folds) if i>0}, {2023+i: f[6] for i,f in enumerate(folds)}, {2023+i: f[5][4] for i,f in enumerate(folds) if i>0}




def prefix_inclusion(u,yr):
    # Earlier observed ball must permit a later delivery in same over.
    # Current score and legal balls are reconstructed by prefix_rows, so these constraints are pre-outcome.
    runs=np.array([0,2,1,4,1,6,0]); left=6-u.ball.to_numpy(); wide=np.arange(7)==2
    after=left[:,None]+wide[None,:]
    need=u.need.fillna(1000).to_numpy()[:,None]-runs[None,:]
    allowed=(after>0)&(need>0);allowed[:,6]=False
    if yr==2026:
        # A uniformly sampled later delivery provides more chances to see an extra.
        # Approximate expected surviving legal deliveries by a simple Poisson run process.
        from scipy.special import gammaincc
        # Number of future legal balls, allowing for early chase finish. Approximate scoring pace.
        pace=1.45+0.32*(u.rate.fillna(1.55).clip(1.55,3).to_numpy()-1.55)
        occ=np.zeros_like(need,dtype=float)
        for k in range(6):
            survive=gammaincc(need.clip(1,None), (k*pace)[:,None])
            occ+=survive*(after>k)
        # Relative likelihood of observing an outcome in a prefix, up to common factor.
        W=np.where(allowed,occ,0)
    else:W=allowed.astype(float)
    return np.log(W.clip(1e-20))

def cond_fit(t,n,hlen,hist,src,tr,inc,iterations=110,drift=0,aux_weight=1.0):
    X,sc=mixed_matrix(t,n,hist,src,tr);m=len(sc);y=pd.Categorical(t.label[:n],categories=labels).codes;G=np.eye(7)[y]
    scale=1/np.sqrt(1/sc**2+.11*np.asarray(X[:n].power(2).sum(0)).ravel());X=X.multiply(scale).tocsr();reg=(scale/sc)**2
    offset,groups=random_design(t,tr,n);blocks=[X];sizes=[m]
    for idx,k,v,C,pre in groups:
        blocks.append(sparse.csr_matrix((v,idx,np.arange(len(t)+1)),shape=(len(t),k)));sizes.append(k)
    matrix=sparse.hstack(blocks,format='csr');A=matrix[:n];B=A.T.tocsr();slices=[slice(i,i+l) for i,l in zip(np.cumsum(sizes)[:-1],sizes[1:])]
    # A three-run delivery is grouped with doubles; near the target, true three is never observable if need==3.
    # All observed rows should satisfy the coarse feasibility rule, except for anomalies audit separately.
    print('impossible prior observed',np.sum(inc[np.arange(n-hlen),y[hlen:]]<-40), 'of',n-hlen,flush=True)
    wt=np.ones(n);wt[hlen:]=aux_weight
    def project(x):
        x=x.reshape(-1,7);w=x.copy()
        for (_,k,v,C,pre),sl in zip(groups,slices):w[sl]=(x[sl]*pre)@C.T
        return w
    def objective(x):
        w=project(x);a=x.reshape(-1,7);g=a.copy();g[:m]*=reg[:,None]
        for (_,k,v,C,pre),sl in zip(groups,slices):g[sl]*=pre**2
        score=A@w+offset[:n];score[hlen:]+=inc;q=softmax(score,axis=1)
        loss=.5*(a*g).sum()-np.dot(wt,np.log(q[np.arange(n),y].clip(1e-50)));grad=B@((q-G)*wt[:,None])
        for (_,k,v,C,pre),sl in zip(groups,slices):grad[sl]=(grad[sl]@C)*pre
        return loss,(g+grad).ravel()
    f=minimize(objective,np.zeros(matrix.shape[1]*7),jac=True,method='L-BFGS-B',options=dict(maxiter=iterations,ftol=1e-10));print('conditional',f.nit,f.fun/n,flush=True)
    return centered(matrix[n:]@project(f.x)+offset[n:])



def extended_prefix(src,yr):
    rec=[]
    for i,r in enumerate(src.itertuples()):
        balls=[r.batter_balls,r.non_striker_balls];runs=[r.batter_runs,r.non_striker_runs];tokens=r.this_over.split() if isinstance(r.this_over,str) else []
        side=0;left=r.balls_remaining;score=r.score;wickets=r.wickets;alive=[True,True]
        for j in reversed(range(len(tokens))):
            u=tokens[j]
            if u in ('1','3'):side=1-side
            if u=='W':
                alive[side]=False;wickets-=1;left+=1
                if not any(alive):break
                continue
            rr=0 if u=='.' else 1 if u=='wd' else int(u);score-=rr;left+=u!='wd'
            if not alive[side]:continue
            if u!='wd':balls[side]-=1;runs[side]-=rr
            if balls[side]<0 or runs[side]<0:alive[side]=False;continue
            rec.append((i,side,balls[side],runs[side],left,score,tokens[j-1] if j else '-',tokens[:j].count('wd'),j,{' .':0,'.':0,'2':1,'3':1,'wd':2,'4':3,'1':4,'6':5}[u],wickets))
    z=pd.DataFrame(rec,columns=['ix','side','bb','br','left','points','prev','wd','j','result','outs']);a=src.iloc[z.ix].reset_index(drop=True);z['bat']=a.batter_id.where(z.side==0,a.non_striker_id);z['sr']=z.br/z.bb.clip(lower=1)
    if yr<2026:
        keep=~pd.DataFrame(dict(match=a.match_id,inn=a.innings,over=a.over,j=z.j)).duplicated();z=z[keep].reset_index(drop=True)
    u=src.iloc[z.ix].copy().reset_index(drop=True);u['label']=labels[z.result.to_numpy()];u['batter_id']=z.bat
    for c in ['role','bat_hand','career_strike_rate','career_bat_avg']:u[c]=z.bat.map(p[c])
    u['batter_balls']=z.bb;u['batter_runs']=z.br;u['sr']=z.sr;u['bowler_balls']-=z.left-u.balls_remaining;u['bowler_runs']-=u.score-z.points;u['bowler_wickets']-=u.wickets-z.outs;u['wickets']=z.outs;u['score']=z.points;u['balls_remaining']=z.left;u['need']=u.target-u.score;u['rate']=u.need/u.balls_remaining;u['econ']=u.bowler_runs/u.bowler_balls.clip(lower=1);u['prev_ball']=z.prev;u['delivery']=z.j+1;u['ball']=z.j+1-z.wd;u['this_over']=[' '.join(st.split()[:j]) for st,j in zip(u.this_over,z.j)];u['lag2']=u.this_over.str.split().str[-2].fillna('-')
    for k,token in enumerate([r'\.','1','2','4','6','W','wd']):u['num'+str(k)]=u.this_over.str.count(token)
    u['fielders_out']=4
    return u

def ext_fold(yr,hist,src,dst,drift):
    u=extended_prefix(src,yr);hlen=len(hist);n=hlen+len(u);t=pd.concat([hist,u,dst],ignore_index=True);tr=trajectory(pd.concat([hist,src]),yr)
    print('enhanced prefix',len(u),flush=True)
    t['is_aux']=((t.index>=hlen)&(t.index<n)).astype(int);t['expected_out']=t.fielders_out.astype(float)-4
    approx=ndtr(u.batter_id.map(tr.base)+(yr-2023)*u.batter_id.map(tr.velocity));t.loc[hlen:n-1,'expected_out']=np.where(u.need.fillna(0)>40,1.,approx)
    t['own_bound'],t['part_bound'],t['own_dot'],t['stay']=over_counts(t.this_over)
    inc=prefix_inclusion(u,yr);return cond_fit(t,n,hlen,hist,src,tr,inc,drift=drift)

def ext_year(yr,drift=0):
    hist=data[data.season<yr];target=data[data.season==yr];half=target.match_id.isin(target.match_id.unique()[::2]).values;result=np.zeros((len(target),7))
    for mask in ([half,~half] if yr<2026 else [np.ones(len(target),bool)]):
        src=target[~mask] if yr<2026 else target;result[mask]=ext_fold(yr,hist,src,target[mask],drift)
    return result


def posterior_covs(t,Q,hist,hq,yr):
    axes=[
      ('batter_id',np.array([[-.417,.464,-.057,-.282,.605,-.11,-.203],[.26,-.012,.032,-.434,-.012,.32,-.154],[.19,.017,.059,.09,.02,-.12,-.256],[.08,0,.012,-.06,.01,-.095,.053]])),
      ('bowler_id',np.array([[-.185,.08,-.88,.245,.106,.314,.32],[-.48,-.02,.226,.185,-.019,.26,-.152],[-.168,-.135,.12,-.08,-.133,-.09,.486]]))]
    V=np.zeros((len(t),7,7))
    for key,A in axes+[('vs',np.array([[-.012,-.016,-.035,.35,-.04,.40,-.647]]))]:
        H=hist[key] if key!='vs' else hist.batter_id+hist.spin.astype(str)
        T=t[key] if key!='vs' else t.batter_id+t.spin.astype(str)
        I=pd.Index(pd.concat([H,T]).unique())
        ix=I.get_indexer(H);j=I.get_indexer(T)
        k=len(I)
        C=A.T@A+.045**2*np.eye(7)
        P=np.tile(np.linalg.inv(C),(k,1,1))
        for a in range(7):
            for b in range(7):
                P[:,a,b]+=np.bincount(ix,weights=hq[:,a]*((a==b)-hq[:,b]),minlength=k)
        # approx effective number of identifiable previous deliveries observed in the target batch
        seen=t.delivery.to_numpy()-1
        if yr<2026:seen=seen*.10
        if key!='bowler_id':seen=seen*.41
        score=np.bincount(j,weights=seen,minlength=k)
        qm=np.stack([np.bincount(j,weights=Q[:,a]*seen,minlength=k) for a in range(7)],axis=1)/(1e-6+score[:,None])
        P+=score[:,None,None]*(np.eye(7)[None]*qm[:,:,None]-qm[:,:,None]*qm[:,None,:])
        V+=np.linalg.inv(P)[j]
    return V

def marginalize(Q,V,scale):
    # Gauss-Hermite-compatible symmetric sigma points, integrate softmax.
    L=np.linalg.cholesky(V+1e-9*np.eye(7))*np.sqrt(7*scale)
    v=np.log(Q)
    result=np.zeros_like(Q)
    for k in range(7):
        result+=softmax(v+L[:,:,k],axis=1)+softmax(v-L[:,:,k],axis=1)
    return result/14




def decision_weighted(q,wt):
    mass=wt@q;count=mass.copy();hits=mass*.18
    for _ in range(45):
        den=count+mass;a=((q-hits/den)/den).argmax(1);count=.8*count+.2*np.bincount(a,weights=wt,minlength=7);hits=.8*hits+.2*np.bincount(a,weights=wt*q[np.arange(len(a)),a],minlength=7)
    return a

def eval9(t,z,P):
    w=28/t.groupby(['match_id','innings']).id.transform('size').values;a=decision_weighted(P,w)
    cm=np.bincount(z*7+a,weights=w,minlength=49).reshape(7,7);f=2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1),1e-9)
    return f,np.average(-np.log(P[np.arange(len(z)),z]),weights=w)

from threadpoolctl import threadpool_limits
with threadpool_limits(limits=1):
    submission, predictions, original_joint, historical_q, original_mixed = run_seven(workers=1)
    v9={}; extended_scores={}
    for year in [2024,2025,2026]:
        hist=data[data.season<year];rows=data[data.season==year].reset_index(drop=True)
        q=predictions[year][2]
        cold=new_player(rows,hist)
        covariance=posterior_covs(rows,q,hist,historical_q[year],year)
        posterior=np.where(cold[:,None],q,marginalize(q,covariance,2.0))
        corrected=ext_year(year,0); extended_scores[year]=corrected
        v9[year]=softmax(np.log(posterior)+np.where(cold[:,None],0.0,0.35)*(corrected-centered(original_mixed[year])),axis=1)
        if year<2026:
            z=pd.Categorical(rows.label,categories=labels).codes
            print(year,'V7',eval9(rows,z,q)[0].mean(),'V9',eval9(rows,z,v9[year])[0].mean())
    import pickle;pickle.dump((v9,predictions,original_mixed,original_joint,extended_scores),open('v10probs.pkl','wb'))
    rows=data[data.season==2026].reset_index(drop=True)
    final=pd.DataFrame({'id':rows.id,'label':labels[decision(v9[2026])]})
    assert final.shape==(30000,2) and final.id.is_unique and final.id.equals(read('test').id)
    assert set(final.label)==set(labels) and final.notna().all().all()
    final.to_csv('SuperOver-V9.csv',index=False,lineterminator='\n')
    import hashlib
    print('Changed vs V7:',sum(final.label!=submission.label))
    print('Generated SHA-256:',hashlib.sha256(Path('SuperOver-V9.csv').read_bytes()).hexdigest())
    print('Reference SHA-256:',"72e1c42f661932291dc2b4fc0b611224d61de27c753621981a6998123fe262a6")

def challenge(q,w,ret,signals,scale=1):
    n=len(q);i=np.arange(n)
    a=decision_weighted(q,w);out=a.copy();used=np.zeros(n,bool)
    for X,cut in signals:
        p=softmax(np.log(q)+X.clip(-2,2),axis=1)
        b=decision_weighted(p,w)
        den=w@p+np.bincount(b,weights=w,minlength=7)
        hit=np.bincount(b,weights=w*p[i,b],minlength=7)
        U=(p-hit/den)/den*w.sum()
        mask=ret&~used&(U[i,b]-U[i,a]>cut*scale)
        out[mask]=b[mask];used|=mask
    return out
def signals12(q,base,mixed,original,ext):
    return [(centered(mixed)-centered(original),.15),(centered(np.log(q)-np.log(base)),.01),(centered(ext)-centered(mixed),.01)]
def v10_export(year,q,base,mixed,original,ext):
    rows=data[data.season==year].reset_index(drop=True)
    ret=~new_player(rows,data[data.season<year])
    test=year==2026
    w=np.ones(len(rows)) if test else 28/rows.groupby(['match_id','innings']).id.transform('size').values
    a=decision_weighted(q,w)
    b=challenge(q,w,ret,signals12(q,base,mixed,original,ext),1.1)
    assert np.array_equal(a[~ret],b[~ret])
    print(year,'changed',sum(b!=a))
    if not test:
        z=pd.Categorical(rows.label,categories=labels).codes
        for name,pred in [('V9',a),('V10',b)]:
            m=np.bincount(7*z+pred,weights=w,minlength=49).reshape(7,7)
            f=2*m.diagonal()/(m.sum(0)+m.sum(1))
            print(name,round(f.mean(),7),np.round(f,5))
    else:
        from hashlib import sha256
        df=pd.DataFrame({'id':rows.id,'label':labels[b]})
        assert len(df)==30000 and df.id.equals(read('test').id) and df.id.is_unique
        assert df.notna().all().all() and set(df.label)==set(labels)
        df.to_csv('SuperOver-V10.csv',index=False,lineterminator='\n')
        print('SHA256',sha256(Path('SuperOver-V10.csv').read_bytes()).hexdigest())
        return df

for year in [2024,2025,2026]:
    result=v10_export(year,v9[year],predictions[year][2],original_mixed[year],original_joint[year],extended_scores[year])
