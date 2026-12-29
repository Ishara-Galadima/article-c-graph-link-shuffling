"""RO3 Stage 1: data, causal risk history, allocation and evaluation (see PROTOCOL_RO3_STAGE1.md)."""
import numpy as np, pandas as pd
U = '/mnt/user-data/uploads/'
K, RESERVE, L = 20, 4, 45

def pct(v, u):
    r = np.empty(len(v)); r[np.lexsort((u, v))] = (np.arange(len(v)) + 1) / len(v); return r

class Release:
    def __init__(s, t):
        s.tag = t
        z = np.load(U + f'ATBIF_Q16_PHASE186/phase186_20261223_182921_902/{t}/Q16_predictors.npz')
        lab = np.load(U + f'ATBIF_Q16_PHASE186/phase186_20261223_182921_902/{t}/Q16_labels.npz')
        assert np.array_equal(lab['row_id'], z['row_id'])
        day = z['calendar_day_index'].astype(int); user = z['user'].astype(str)
        C = np.column_stack([z['parent'][:, :98], z['personal_history'], z['peer_context'], z['adaptive_pre'], z['adaptive_trace']]).astype(np.float32)
        ref = day < 200
        mu, sd = C[ref].mean(0, dtype=float), np.maximum(C[ref].std(0, dtype=float), 1e-3)
        dec = pd.read_csv(U + f'ATBIF_Q16_PHASE187/phase187_20261223_184738_615/{t}/locked_decisions.csv.gz', dtype={'user': str}, float_precision='round_trip')
        sc = np.load(U + f'PhD-Thesis/RO3_STAGE1_2026-12-24/inputs/{t}_scores.npz')
        pos = pd.Series(np.arange(len(day)), index=z['row_id'])
        ix = pos[dec.row_id].to_numpy()
        assert (day[ix] == dec.day.to_numpy()).all() and (user[ix] == dec.user.to_numpy()).all()
        q = pd.Series(np.arange(len(sc['row_id'])), index=sc['row_id'])[dec.row_id].to_numpy()
        s.C = np.clip((C[ix] - mu) / sd, -8, 8).astype(np.float32)
        s.d = dec; s.day = dec.day.to_numpy(); s.user = dec.user.to_numpy(str); s.y = lab['label'][ix].astype(int)
        s.sabm = np.empty(len(ix)); s.ae = np.empty(len(ix))
        s.groups = [g for g in np.split(np.arange(len(ix)), np.flatnonzero(np.diff(s.day)) + 1)]
        for g in s.groups:
            s.sabm[g] = pct(sc['sabm'][q][g], s.user[g]); s.ae[g] = pct(sc['ae'][q][g], s.user[g])
        assert np.allclose((s.sabm + s.ae) / 2, dec.fused, atol=1e-9)
        s.fused = dec.fused.to_numpy(copy=True)
        s.names, s.ui = np.unique(s.user, return_inverse=True)
        s.D = s.day - 200; s.nd = s.D.max() + 1
        # eligibility: >=3 observed days in the previous 14 calendar days (days 150+ are known)
        code = pd.Series(np.arange(len(s.names)), index=s.names).reindex(user).to_numpy(); ok = ~np.isnan(code)
        obs = np.zeros((len(s.names), day.max() - 150 + 2), int); obs[code[ok].astype(int), day[ok] - 150 + 1] = 1
        cum = obs.cumsum(1); j = s.day - 150
        s.elig = cum[s.ui, j] - cum[s.ui, np.maximum(j - 14, 0)] >= 3
        m = pd.read_csv(U + f'ATBIF_Phase187_Package_20261223_184724/ATBIF_Q16_Phase187/{t}/markers.csv', dtype={'user': str}).set_index('user').marker_day
        s.marker = pd.Series(s.user).map(m).to_numpy(float)
        s.later = (s.y == 1) & (s.day >= s.marker); early = (s.y == 1) & (s.day < s.marker)
        s.long = np.intersect1d(s.user[early], s.user[s.later]); s.later &= np.isin(s.user, s.long)
        s.R0 = np.column_stack([s.sabm, s.ae, s.fused, np.minimum(s.sabm, s.ae), np.maximum(s.sabm, s.ae)])
        s.H = s.history()
    def grid(s, v, fill=np.nan):
        g = np.full((len(s.names), s.nd), fill); g[s.ui, s.D] = v; return g
    def history(s):
        """Summaries of the 45 calendar days strictly before each user-day."""
        top = np.zeros(len(s.day))
        for g in s.groups:
            top[g[np.lexsort((s.user[g], -s.fused[g]))]] = np.arange(1, len(g) + 1)
        s.rank = top; out = []
        ob = s.grid(1., 0.)
        roll = lambda g, w: (lambda c: np.stack([c[:, t] - c[:, max(t - w, 0)] for t in range(s.nd)], 1))(np.c_[np.zeros(len(g)), g.cumsum(1)])
        n = roll(ob, L); out.append(n)
        for v in (s.sabm, s.ae, s.fused):
            g = s.grid(v); z = np.nan_to_num(g)
            mean = np.divide(roll(z, L), n, out=np.zeros_like(n), where=n > 0); out.append(mean)
            out.append(np.stack([np.zeros(len(g))] + [z[:, max(t - L, 0):t].max(1) for t in range(1, s.nd)], 1))
            n7 = roll(ob, 7); out.append(np.divide(roll(z, 7), n7, out=np.zeros_like(n), where=n7 > 0))
            last = np.zeros_like(z); 
            for t in range(1, s.nd): last[:, t] = np.where(ob[:, t - 1] > 0, z[:, t - 1], last[:, t - 1])
            out.append(last)
        for k in (5, 10, 20): out.append(roll(s.grid((top <= k) * 1., 0.), L))
        for hl in (3, 7, 14):
            e = s.grid((top <= 20) * 1., 0.); a = .5 ** (1 / hl); w = np.zeros_like(e)
            for t in range(1, s.nd): w[:, t] = a * (w[:, t - 1] + e[:, t - 1])
            out.append(w)
        e = s.grid((top <= 20) * 1., 0.); since = np.full_like(e, L + 1.)
        for t in range(1, s.nd): since[:, t] = np.where(e[:, t - 1] > 0, 1, np.minimum(since[:, t - 1] + 1, L + 1))
        out.append(since)
        return np.column_stack([o[s.ui, s.D] for o in out]).astype(np.float32)
    def donor(s, seed=42):
        """Within-day derangement: row whose history is used in the SH control."""
        r = np.random.default_rng(seed); o = np.empty(len(s.day), int)
        for g in s.groups: p = r.permutation(g); o[p] = np.roll(p, 1)
        return o

def allocate(r, score, base='Q13'):
    f = r.d[base].to_numpy(bool).copy()
    for g in r.groups:
        c = g[r.elig[g]]
        if not len(c): continue
        keep = c[np.lexsort((r.user[c], -r.fused[c], -score[c]))[:RESERVE]]
        old = g[f[g]]; add = keep[~f[keep]]; drop = old[~np.isin(old, keep)]
        drop = drop[np.lexsort((r.user[drop], -r.fused[drop]))][len(drop) - len(add):]
        f[drop] = False; f[add] = True
    assert all(f[g].sum() == min(K, len(g)) for g in r.groups); return f
def topk(r, score):
    f = np.zeros(len(score), bool)
    for g in r.groups: f[g[np.lexsort((r.user[g], -r.fused[g], -score[g]))[:K]]] = True
    return f
def accounts(r, f):
    return pd.Series(f[r.later].astype(float)).groupby(r.user[r.later]).mean()
def summary(r, f):
    p = r.y == 1; a = accounts(r, f)
    return dict(insiders=len(np.unique(r.user[p & f])), of=len(np.unique(r.user[p])), malicious_days=int((p & f).sum()), of_days=int(p.sum()),
                later_hits=int((f & r.later).sum()), later_days=int(r.later.sum()), later_pct=100 * f[r.later].mean(), macro_later_pct=100 * a.mean(),
                later_accounts=int((a > 0).sum()), FPR_pct=100 * (f & ~p).sum() / (~p).sum())
def boot(x, seed=42):
    x = np.asarray(x); g = np.random.default_rng(seed); b = x[g.integers(len(x), size=(10000, len(x)))].mean(1)
    return 100 * x.mean(), *(100 * np.quantile(b, [.025, .975]))
