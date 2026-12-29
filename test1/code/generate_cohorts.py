"""RO1 and RO2 confirmation test: the earlier incident generator, unchanged, with eight new cohorts and one added group.
The added group (S1) are insiders of the four existing types who first raise their own activity slowly over up to 40 active days,
so that an adaptive system learns the higher level before the attack ("slow poisoning"). Employees changed in any earlier test cannot be chosen.
Writes eight cohorts (activity only) and a separate sealed list of who was changed.
Usage: python generate_cohorts.py --inputs DIR --out DIR --sealed DIR --seed SECRET_NUMBER
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from vary import vary, M

CH = ['n_logon', 'n_device', 'n_file', 'n_http', 'n_email']
TYPES = ['K1_leaver_removable', 'K2_colleague_machines', 'U1_cloud_upload', 'U2_mail_forwarding']   # K = known, U = unseen
NEW = ['S1_slow_poisoning']   # an existing type, preceded by a slow rise in the employee's own activity
BENIGN = ['B1_role_change', 'B2_busy_project', 'B3_new_usb_user', 'B4_harmless_job_search']
COHORTS, PER_TYPE, PER_NEW, FIRST, LAST = 8, 10, 10, 205, 480
RAMP = 40   # active days of slow rise
CONFIRMED = ['K1_leaver_removable'] * 2 + ['K2_colleague_machines']   # past incidents per cohort, days 150-174, labels given to ATBIF

def incident(kind, days, pc, others, r, prep_days=None):
    """days: the employee's active days from onset. Returns [(day, pc, work, counts, malicious)] and the marker day."""
    out = []; rest = r.uniform(0, .4); hour = lambda: int(r.random() >= rest)
    def add(d, p, **n): out.append((int(d), p, hour(), n))
    prep = days[days < days[0] + (prep_days or r.integers(20, 46))]; late = days[days > prep[-1]]; late = late[late <= prep[-1] + r.integers(14, 43)]
    rate, rate2 = r.uniform(.4, .9), r.uniform(.35, .85)
    if kind == 'K1_leaver_removable':
        copies = r.random() < .5; top = r.integers(5, 13); dev = r.integers(4, 17)
        for d in prep:
            if r.random() < rate: add(d, pc, n_http=r.integers(1, top + 1), n_email=r.integers(1, 4) if r.random() < .3 else 0)
        for d in late:
            if r.random() < rate2: add(d, pc, n_device=2 * max(1, r.poisson(dev / 2)), n_file=r.integers(2, 21) if copies else 0)
    if kind == 'K2_colleague_machines':
        top = r.integers(3, 11); pool = r.choice(others, r.integers(3, 16), replace=False)
        for i, d in enumerate(prep):
            if r.random() < .15 + .35 * i / len(prep): add(d, r.choice(pool), n_logon=2, n_file=r.integers(1, top + 1))
        for d in late:
            if r.random() < rate2: add(d, r.choice(pool), n_logon=2, n_file=r.integers(1, top + 1), n_email=r.integers(1, 5))
    if kind == 'U1_cloud_upload':
        top = r.integers(8, 41)
        for d in prep:
            if r.random() < rate: add(d, pc, n_http=r.integers(1, 7))
        for d in late:
            if r.random() < rate2: add(d, pc, n_http=r.integers(4, top + 1))
    if kind == 'U2_mail_forwarding':
        top = r.integers(4, 16)
        for d in prep:
            if r.random() < rate: add(d, pc, n_file=r.integers(1, 9))
        for d in late:
            if r.random() < rate2: add(d, pc, n_email=r.integers(2, top + 1))
    if kind == 'N1_after_hours_copying':
        top = r.integers(5, 16)
        for d in prep:
            if r.random() < rate: out.append((int(d), pc, 0, dict(n_logon=2, n_file=r.integers(1, 9))))
        for d in late:
            if r.random() < rate2: out.append((int(d), pc, 0, dict(n_logon=2, n_device=2 * r.integers(1, 5), n_file=r.integers(2, top + 1))))
    if kind == 'N2_slow_leak':
        for d in prep:
            if r.random() < rate: add(d, pc, n_file=r.integers(1, 4))
        for d in late:
            if r.random() < rate2: add(d, pc, n_file=r.integers(1, 5), n_email=r.integers(1, 5))
    lateset = set(late.tolist()); hit = [o[0] for o in out]
    first_late = min([d for d in hit if d in lateset], default=None)
    return out, first_late, sum(d in lateset for d in hit), sum(d not in lateset for d in hit)

def harmless(kind, days, pc, r):
    out = []; end = days[0] + r.integers(20, 90); w = days[days <= end]
    for d in w:
        if kind == 'B2_busy_project' and r.random() < .6: out.append((int(d), pc, 0, dict(n_logon=2, n_http=r.integers(5, 31), n_file=r.integers(0, 6), n_email=r.integers(1, 9))))
        if kind == 'B3_new_usb_user' and r.random() < .5: out.append((int(d), pc, 1, dict(n_device=2 * r.integers(1, 5), n_file=r.integers(1, 9))))
        if kind == 'B4_harmless_job_search' and r.random() < .6: out.append((int(d), pc, 1, dict(n_http=r.integers(1, 10), n_email=r.integers(0, 3))))
    return out

def main():
    a = argparse.ArgumentParser(); [a.add_argument('--' + x, required=True, type=Path) for x in ('inputs', 'out', 'sealed')]; a.add_argument('--seed', required=True, type=int); a = a.parse_args()
    a.out.mkdir(parents=True); a.sealed.mkdir(parents=True); r = np.random.default_rng(a.seed)
    g = pd.read_csv(a.inputs / 'r62_edges.csv.gz', dtype={'user': str, 'pc': str})
    actors = set((a.inputs / 'r62_incident_actors.txt').read_text().split()); g = g[~g.user.isin(actors)]
    active = {u: np.sort(d.unique()) for u, d in g.groupby('user').day}; pcs = g.groupby(['user', 'pc']).size().reset_index(name='k').sort_values('k').groupby('user').pc.last()
    allpc = pcs.to_numpy()
    earlier = set((a.inputs / 'used_in_earlier_tests.txt').read_text().split())   # employees changed in either earlier locked test
    pool = [u for u in sorted(active) if u not in earlier and (active[u] < 200).sum() >= 100 and active[u][-1] >= 300]
    pool = list(r.permutation(pool)); truth, seal, ramp = [], [], []
    for c in range(COHORTS):
        add, scale, known = [], [], []
        for kind in CONFIRMED:
            while True:
                u = pool.pop(); d = active[u]; days = d[(d >= 150) & (d <= 174)]
                if len(days) < 12: continue
                ev, mark, late, prep = incident(kind, days, pcs[u], allpc[allpc != pcs[u]], r, r.integers(8, 15))
                if mark is not None and prep >= 1: break
            add += [dict(day=x[0], user=u, pc=x[1], work=x[2], **x[3]) for x in ev]; known += sorted({(u, x[0]) for x in ev}); seal.append((c, u, 'confirmed_' + kind, int(days[0])))
        pd.DataFrame(known, columns=['user', 'day']).to_csv(a.out / f'cohort{c + 1}_confirmed_incidents.csv', index=False)
        for kind in TYPES + NEW + BENIGN:
            made = 0
            while made < (PER_NEW if kind in NEW else PER_TYPE):
                u = pool.pop(); d = active[u]; lastday = min(d[-1], LAST); start = r.integers(FIRST, max(FIRST + 1, lastday - 75)); days = d[(d >= start) & (d <= lastday)]
                if len(days) < 30: continue
                if kind in TYPES + NEW:
                    before = d[(d >= 150) & (d < start)][-RAMP:]
                    if kind in NEW and len(before) < RAMP: continue
                    ev, mark, late, prep = incident(TYPES[made % 4] if kind in NEW else kind, days, pcs[u], allpc[allpc != pcs[u]], r)
                    if mark is None or late < 4 or prep < 3: continue
                    truth += [(c, u, kind, x[0], mark) for x in ev]
                    if kind in NEW:   # target level = upper quartile, per channel, of what the incident adds on the days from the marker day
                        q = np.quantile(pd.DataFrame([x[3] for x in ev if x[0] >= mark]).reindex(columns=CH).fillna(0).to_numpy(float), .75, axis=0)
                        for i, b in enumerate(before):
                            n = np.rint(q * (i + 1) / RAMP).astype(int)
                            if n.sum(): add.append(dict(day=int(b), user=u, pc=pcs[u], work=1, **dict(zip(CH, n.tolist())))); ramp.append((c, u, int(b)))
                elif kind == 'B1_role_change':
                    scale.append((u, int(days[0]), r.uniform(.6, 1.8, 5), str(r.choice(allpc)))); ev = []
                else: ev = harmless(kind, days, pcs[u], r)
                add += [dict(day=x[0], user=u, pc=x[1], work=x[2], **x[3]) for x in ev]; seal.append((c, u, kind, int(days[0]))); made += 1
        x = vary(g.assign(**{m: 0 for m in M}), 2, int(np.random.default_rng([a.seed, c]).integers(2**31))); x[CH] = x[CH].astype(int)
        for u, d0, k, newpc in scale:
            m = (x.user == u) & (x.day >= d0); x.loc[m, CH] = np.rint(x.loc[m, CH].to_numpy() * k).astype(int); x.loc[m & (x.pc == pcs[u]), 'pc'] = newpc
        x = pd.concat([x, pd.DataFrame(add).reindex(columns=x.columns).fillna({k: 0 for k in CH})]); x[CH] = x[CH].astype(int)
        x = x.groupby(['day', 'user', 'pc', 'work'])[CH].sum().reset_index(); x = x[x[CH].sum(axis=1) > 0]
        x.to_csv(a.out / f'cohort{c + 1}_edges.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    pd.DataFrame(truth, columns=['cohort', 'user', 'type', 'day', 'marker_day']).drop_duplicates().to_csv(a.sealed / 'SEALED_malicious_days.csv', index=False)
    pd.DataFrame(ramp, columns=['cohort', 'user', 'day']).to_csv(a.sealed / 'SEALED_ramp_days.csv', index=False)
    pd.DataFrame(seal, columns=['cohort', 'user', 'type', 'start_day']).to_csv(a.sealed / 'SEALED_changed_accounts.csv', index=False)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    print(json.dumps({p.name: sha(p) for p in sorted(a.out.iterdir()) + sorted(a.sealed.iterdir()) + [Path(__file__), Path(__file__).with_name('vary.py')]}, indent=1))

if __name__ == '__main__': main()
