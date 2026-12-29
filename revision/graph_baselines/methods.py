"""Local versions of the compared methods. Settings are fixed in PROTOCOL.md. Every method returns one risk score per employee-day from day 200.
Label-free methods learn from days 0-149 of the tested release. Supervised methods learn from the other release only."""
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
K = 24; SEQ = 14
class Data:
    def __init__(s, t, level, draw, root='/tmp/se', edges=False, labels=False):
        z = np.load(f'{root}/d_{t}_{level}_{draw}.npz'); [setattr(s, k, z[k]) for k in z.files]; s.test = np.flatnonzero(s.day >= 200); s.early = np.flatnonzero(s.day < 150)
        s.y = np.load(f'{root}/y_{t}.npz')['y'].astype(int) if labels else None
        s.E = np.vstack([np.load(f'{root}/e_{t}_{level}_{draw}.npy'), np.zeros((1, 9, 12), 'float32')]) if edges else None
        n = len(s.day); tab = np.full((s.user.max() + 1, s.day.max() + SEQ), n); tab[s.user, s.day + SEQ - 1] = np.arange(n); s.loc = tab[s.user[:, None], s.day[:, None] + np.arange(SEQ)]   # missing days point to a zero row
        s.S = np.vstack([np.column_stack([s.X, np.ones(n)]), np.zeros((1, s.X.shape[1] + 1))]).astype('float32')
    def seq(s, i): return torch.from_numpy(s.S[s.loc[i]])
    def edge(s, i): return torch.from_numpy(s.E[s.loc[i]])
def batches(ids, size, rng): return np.array_split(rng.permutation(ids), max(1, len(ids) // size))
def step(o, net, loss): o.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step()
# --- label-free -------------------------------------------------------------------------------------------------------
def rule(name): return lambda te, tr, seed: getattr(te, name)[te.test]
def table(d, past): return np.column_stack([d.X, d.past]) if past else d.X
def iforest(past):
    def f(te, tr, seed):
        from sklearn.ensemble import IsolationForest
        x = table(te, past); return -IsolationForest(n_estimators=300, max_samples=4096, random_state=seed).fit(x[te.early]).score_samples(x[te.test])
    return f
def isfl(te, tr, seed, epochs=300):
    """ISFL-AE local version: one shared encoder, one decoder per employee (Kim and Kim, 2026). First 120 days train, days 120-149 choose the epoch."""
    import tempfile, pathlib, isfl_ae as I
    a, b = np.flatnonzero(te.day < 120), np.flatnonzero((te.day >= 120) & (te.day < 150)); lo, sp = I.fit_scaler(te.X, a); x = ((te.X - lo) / sp).astype('float32')
    m, _ = I.global_fit(x, a, b, epochs=30, seed=seed); [p.requires_grad_(False) for p in m.encoder.parameters()]; z, _ = I.infer_global(m, x, np.arange(len(x)), 'cpu')
    with tempfile.TemporaryDirectory() as q: s, _ = I.personalized_fit(m, x, z, te.user, a, b, te.test, pathlib.Path(q) / 'g', epochs=epochs)
    return s
class LSTMAE(nn.Module):
    def __init__(s, d): super().__init__(); s.a = nn.LSTM(d + 1, 32, batch_first=True); s.b = nn.LSTM(32, 32, batch_first=True); s.o = nn.Linear(32, d)
    def forward(s, x): h = s.a(x)[1][0][-1]; return s.o(s.b(h[:, None].expand(-1, SEQ, -1))[0])
def lstm_ae(te, tr, seed, epochs=5):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = LSTMAE(te.X.shape[1]); o = torch.optim.Adam(net.parameters(), lr=.001)
    err = lambda x: ((net(x) - x[:, :, :-1]).square().mean(2), x[:, :, -1])
    for _ in range(epochs):
        for i in batches(te.early, 512, rng): e, m = err(te.seq(i)); step(o, net, (e * m).sum() / m.sum())
    with torch.no_grad(): return np.concatenate([err(te.seq(i))[0][:, -1].numpy() for i in np.array_split(te.test, len(te.test) // 4096 + 1)])
# --- supervised on the other release ------------------------------------------------------------------------------------
def forest(past):
    def f(te, tr, seed):
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(300, min_samples_leaf=5, class_weight='balanced_subsample', max_samples=.25, random_state=seed).fit(table(tr, past)[tr.test], tr.y[tr.test]).predict_proba(table(te, past)[te.test])[:, 1]
    return f
def xgb(past):
    def f(te, tr, seed):
        from xgboost import XGBClassifier
        y = tr.y[tr.test]; return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=.1, subsample=.8, colsample_bytree=.8, scale_pos_weight=(y == 0).sum() / y.sum(), tree_method='hist', n_jobs=1, random_state=seed).fit(table(tr, past)[tr.test], y).predict(table(te, past)[te.test], output_margin=True)
    return f
def layers(k, h): return nn.ModuleList([nn.TransformerEncoderLayer(k, h, 64, dropout=0., batch_first=True) for _ in range(2)])
class Encoder(nn.Module):
    def __init__(s, d): super().__init__(); s.i = nn.Linear(d + 1, K); s.p = nn.Parameter(torch.randn(SEQ, K) * .02); s.l = layers(K, 6); s.o = nn.Linear(K, 1)
    def forward(s, x):
        h = s.i(x) + s.p
        for l in s.l: h = l(h, src_key_padding_mask=x[:, :, -1] == 0)
        return s.o(h[:, -1])[:, 0]
def transformer(te, tr, seed, epochs=5):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = Encoder(te.X.shape[1]); o = torch.optim.Adam(net.parameters(), lr=.001); y = torch.from_numpy(tr.y.astype('float32')); w = torch.tensor(float((tr.y[tr.test] == 0).sum() / tr.y[tr.test].sum())).sqrt()
    for _ in range(epochs):
        for i in batches(tr.test, 512, rng): step(o, net, F.binary_cross_entropy_with_logits(net(tr.seq(i)), y[i], pos_weight=w))
    with torch.no_grad(): return np.concatenate([net(te.seq(i)).numpy() for i in np.array_split(te.test, len(te.test) // 4096 + 1)])
class RoleGAT(nn.Module):
    def __init__(s): super().__init__(); s.w = nn.Linear(K, K); s.l = nn.Linear(K, 1); s.r = nn.Linear(K, 1)
    def forward(s, x, idx, ok): z = s.w(x); a = F.leaky_relu(s.l(z)[:, None] + s.r(z)[idx], .2).squeeze(-1).masked_fill(~ok, -1e8).softmax(1); return F.elu((z[idx] * a[:, :, None]).sum(1))
class Individual(nn.Module):
    def __init__(s): super().__init__(); s.w = nn.Linear(K, 3 * K); s.norm = nn.LayerNorm(K); s.ff = nn.Sequential(nn.Linear(K, 64), nn.ReLU(), nn.Linear(64, K))
    def forward(s, x, idx, ok): q, k, v = s.w(x).chunk(3, -1); a = F.relu((q[:, None] * k[idx]).sum(-1) / K ** .5) * ok; return s.ff(s.norm(x + (v[idx] * a[:, :, None]).sum(1)))
class MSGL(nn.Module):
    """Reduced MSGL: two time scales, role graph, individual graph. Same structure as the thesis version with this article's inputs."""
    def __init__(s, d):
        super().__init__(); s.d = d; s.proj = nn.ModuleList([nn.Linear(d + 1, K) for _ in range(2)]); s.pos = nn.Parameter(torch.randn(2, SEQ, K) * .02); s.layers = nn.ModuleList([layers(K, 6), layers(K, 6)]); s.query = nn.Linear(K * 2, K)
        s.gat = nn.ModuleList([RoleGAT(), RoleGAT()]); s.ind = nn.ModuleList([Individual(), Individual()]); s.reduce = nn.Linear(K * 2, K); s.decoder = nn.Linear(K * 3, d)
    def forward(s, x, role):
        L = []
        for i, q in enumerate([x, x.reshape(len(x), 7, 2, s.d + 1).mean(2)]):
            a = s.proj[i](q) + s.pos[i, :q.size(1)]
            for l in s.layers[i]: a = l(a)
            L.append(a)
        q = s.query(torch.cat([a[:, -1] for a in L], 1)); h = torch.cat([(a * ((a * q[:, None]).sum(-1) / K ** .5).softmax(1)[:, :, None]).sum(1) for a in L], 1); g = s.reduce(h)
        with torch.no_grad():
            f = F.normalize(h - h.mean(1, keepdim=True)); mask = (role[:, None] == role[None]) & (role[:, None] >= 0); sim = (f @ f.T).masked_fill(~mask, -1e8); sim.fill_diagonal_(2.); v, idx = sim.topk(min(8, len(x)), dim=1); ok = v > -1e7
        for l in s.gat: g = l(g, idx, ok)
        pen = g.square().mean(0).clamp_min(1e-9).sqrt().mean()
        for l in s.ind: g = l(g, idx, ok)
        z = torch.cat([h, g], 1); return z, s.decoder(z), pen
class LocalTemporal(nn.Module):
    """Reduced ATHITD: attention over the employee's computers and the day before, then attention over 14 days."""
    def __init__(s, d):
        super().__init__(); s.user = nn.Linear(d + 1, K); s.pc = nn.Linear(5, K); s.rel = nn.Linear(7, K); s.q = nn.Linear(K, K); s.key = nn.Linear(K, K); s.value = nn.Linear(K, K); s.norm = nn.LayerNorm(K); s.pos = nn.Parameter(torch.randn(SEQ, K) * .02); s.long = layers(K, 6); s.decoder = nn.Linear(2 * K, d)
    def forward(s, U, E):
        h = s.user(U); edge = s.pc(E[..., :5]) + s.rel(E[..., 5:]); n = torch.cat([edge, F.pad(h[:, :-1], (0, 0, 1, 0)).unsqueeze(2), h.unsqueeze(2)], 2); on = U[:, :, -1] > 0
        keep = torch.cat([E[..., 10:].sum(-1) > 0, F.pad(on[:, :-1], (1, 0))[..., None], torch.ones_like(on)[..., None]], 2); w = ((s.q(h)[:, :, None] * s.key(n)).sum(-1) / K ** .5).masked_fill(~keep, -1e8).softmax(-1)
        l = s.norm(h + (w[..., None] * s.value(n)).sum(2)); q = l + s.pos
        for m in s.long: q = m(q, src_key_padding_mask=~on)
        z = torch.cat([l[:, -1], q[:, -1]], 1); return z, s.decoder(z)
def probe(z, y, zt):
    from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler
    s = StandardScaler().fit(z); return LogisticRegression(C=1, max_iter=3000, class_weight='balanced').fit(s.transform(z), y).decision_function(s.transform(zt))
def msgl(te, tr, seed, epochs=5):
    torch.manual_seed(seed); net = MSGL(te.X.shape[1]); o = torch.optim.Adam(net.parameters(), lr=.0025); days = lambda d, a, b: [np.flatnonzero(d.day == k) for k in range(a, b) if (d.day == k).any()]; role = lambda d, i: torch.from_numpy(d.role[i])
    for _ in range(epochs):
        for i in days(tr, 0, 150): x = tr.seq(i); y = x[:, -1, :-1].clone(); x[:, -1, :-1] = y.masked_fill(torch.rand_like(y) < .3, 0.); _, p, pen = net(x, role(tr, i)); step(o, net, F.mse_loss(p, y) + .001 * pen)
    with torch.no_grad(): a, b = [np.concatenate([net(d.seq(i), role(d, i))[0].numpy() for i in days(d, 200, d.day.max() + 1)]) for d in (tr, te)]      # rows are sorted by day
    return probe(a, tr.y[tr.test], b)
def athitd(te, tr, seed, epochs=5):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = LocalTemporal(te.X.shape[1]); o = torch.optim.Adam(net.parameters(), lr=.0025)
    for _ in range(epochs):
        for i in batches(tr.early, 512, rng):
            x, e = tr.seq(i), tr.edge(i); y = x[:, -1, :-1].clone(); n = torch.rand_like(y) < .3; x[:, -1, :-1] = y.masked_fill(n, 0.); e[:, -1, :, 5:10] = e[:, -1, :, 5:10].masked_fill((n[:, :5] | n[:, 5:10])[:, None], 0.); _, p = net(x, e); step(o, net, F.mse_loss(p, y))
    with torch.no_grad(): a, b = [np.concatenate([net(d.seq(i), d.edge(i))[0].numpy() for i in np.array_split(d.test, len(d.test) // 2048 + 1)]) for d in (tr, te)]
    return probe(a, tr.y[tr.test], b)
FREE = {'Global counts': rule('rule_global'), 'Maximum rule': rule('rule_max'), 'Increase rule': rule('rule_increase'), 'Isolation forest': iforest(False), 'Isolation forest + own past': iforest(True), 'ISFL-AE (local)': isfl, 'LSTM autoencoder': lstm_ae}
SUPERVISED = {'Random forest': forest(False), 'Random forest + own past': forest(True), 'XGBoost': xgb(False), 'XGBoost + own past': xgb(True), 'Transformer encoder': transformer, 'MSGL (local)': msgl, 'ATHITD (local)': athitd}
METHODS = {**FREE, **SUPERVISED}
