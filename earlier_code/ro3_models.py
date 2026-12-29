"""Five candidate methods. fit(release, rows) -> model; predict(model, release) -> score for every row."""
import numpy as np, lightgbm as lgb, torch
from sklearn.linear_model import LogisticRegression
from ro3_core import L
SEEDS = (42, 7, 19, 73, 101)
def gbm(X, y, threads):
    return [lgb.LGBMClassifier(n_estimators=300, learning_rate=.05, num_leaves=15, min_child_samples=20, colsample_bytree=.5, subsample=.8,
            subsample_freq=1, reg_lambda=5, random_state=s, n_jobs=threads, verbose=-1).fit(X, y).booster_ for s in SEEDS]
gp = lambda ms, X: np.mean([m.predict(X) for m in ms], 0)

class GRU(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.g = torch.nn.GRU(3, 32, batch_first=True); s.o = torch.nn.Linear(32, 1)
    def forward(s, x): return s.o(s.g(x)[0][:, -1])[:, 0]
def seqgrid(r):
    g = np.zeros((len(r.names), L + r.nd, 3), np.float32)
    g[r.ui, r.D + L] = np.column_stack([r.sabm, r.ae, np.ones(len(r.D))]); return g
def seq(r, g, rows, donor):
    t = r.D[rows][:, None] + np.arange(L + 1); x = g[r.ui[rows][:, None], t]
    if donor is not None: x[:, :-1] = g[r.ui[donor[rows]][:, None], t[:, :-1]]
    return torch.from_numpy(x)
def hist(r, donor): return r.H if donor is None else r.H[donor]
def daily(r): return np.column_stack([r.R0, r.C]).astype(np.float32)

class Method:
    def __init__(s, name, threads=2): s.n, s.t = name, threads
    def X(s, r, donor):
        if s.n in ('M1', 'M3'): return np.column_stack([r.R0, hist(r, donor)]).astype(np.float32)
        if s.n == 'M4': return np.column_stack([r.R0, hist(r, donor), r.C]).astype(np.float32)
        return daily(r)
    def fit(s, r, rows, donor=None):
        y = r.y[rows]
        if s.n == 'M2':
            torch.manual_seed(42); rng = np.random.default_rng(42); s.m = GRU(); g = seqgrid(r); o = torch.optim.Adam(s.m.parameters(), 2e-3)
            P, N = rows[y == 1], rows[y == 0]
            for _ in range(15):
                e = rng.permutation(np.r_[P, rng.choice(N, 20 * len(P), replace=False)])
                for i in range(0, len(e), 256):
                    b = e[i:i + 256]; loss = torch.nn.functional.binary_cross_entropy_with_logits(s.m(seq(r, g, b, donor)), torch.from_numpy(r.y[b].astype(np.float32)))
                    o.zero_grad(); loss.backward(); o.step()
            return s
        X = s.X(r, donor)[rows]
        if s.n == 'M1':
            s.mu, s.sd = X.mean(0), np.maximum(X.std(0), 1e-3); s.m = LogisticRegression(C=1., max_iter=2000).fit((X - s.mu) / s.sd, y); return s
        s.m = gbm(X, y, s.t)
        if s.n == 'M5':   # transition and emission constants from training incidents only
            u, d = r.ui[rows], r.D[rows]; pu = np.unique(u[y == 1]); span = act = 0
            for k in pu:
                a = d[(u == k) & (y == 1)]; i = (u == k) & (d >= a.min()) & (d <= a.max()); span += a.max() - a.min() + 1; act += y[i].mean() * i.sum(); 
                s.obs = getattr(s, 'obs', 0) + i.sum()
            s.start = len(pu) / len(rows); s.end = len(pu) / span; s.q = act / s.obs; s.pi = y.mean()
        return s
    def predict(s, r, donor=None):
        if s.n == 'M2':
            g = seqgrid(r); out = []
            with torch.no_grad():
                for i in range(0, len(r.y), 8192): out.append(s.m(seq(r, g, np.arange(i, min(i + 8192, len(r.y))), donor)).numpy())
            return np.concatenate(out).astype(float)
        X = s.X(r, donor)
        if s.n == 'M1': return s.m.decision_function((X - s.mu) / s.sd)
        p = gp(s.m, X); s.p = p
        if s.n != 'M5': return p
        p = np.clip(p, 1e-6, 1 - 1e-6); lr = np.clip(p / (1 - p) * (1 - s.pi) / s.pi, 1e-4, 1e4)
        G = r.grid(lr); b = np.full(len(r.names), s.start); prior = np.zeros(G.shape)
        for t in range(r.nd):   # prior uses days before t only
            prior[:, t] = b; e = np.where(np.isnan(G[:, t]), 1., s.q * np.nan_to_num(G[:, t]) + 1 - s.q)
            post = b * e / (b * e + 1 - b); b = post * (1 - s.end) + (1 - post) * s.start
        bb = prior[r.ui, r.D] if donor is None else prior[r.ui[donor], r.D]
        return bb * s.q * lr / (bb * (s.q * lr + 1 - s.q) + 1 - bb)
