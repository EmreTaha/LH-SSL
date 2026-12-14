"""MCI -> AD conversion from the radius: Harrell's C, Uno's time-dependent AUC, per-scan ROC-AUC and PR-AUC on the
ADNI test split and on AIBL (external test), every Cox model fitted on the ADNI train split.

Cohort: subjects with an MCI scan (diagnosis 2); time 0 = their first MCI scan; event = their first AD scan
(diagnosis 3) after it, otherwise censored at the last scan; scans before the first MCI scan and from the first AD
scan on are not used; subjects with an AD scan at or before their first MCI scan are left out.
  Harrell's C  first MCI scan of each subject, ordinary Cox model on the radius fitted on the train first MCI scans,
               outcome = conversion during the whole follow-up
  Uno's AUC    from the first MCI scan, window 1 y on ADNI and 3 y on AIBL (AIBL has no conversion within 1 y of the
               first MCI scan); start-stop Cox model on the radius of every scan, fitted on train
  ROC / PR     every scan that starts a follow-up interval (the first MCI scan up to the scan before the AD scan, or
               before the last scan without conversion; of same-day scans the last), label = its 1y column on ADNI,
               its 3y column on AIBL; score = the start-stop Cox risk
The radius is standardised with the train statistics of each fit. Point estimate [2.5 - 97.5 % of the estimates on
--n_boot bootstrap resamples of the subjects, the Cox models fixed].

  python evaluate.py --feats <dir>/adni_feats_epoch_110.npz      (AIBL: <dir>/aibl_feats_epoch_110.npz, if present)
"""
import argparse
import os

import numpy as np
import pandas as pd
from lifelines import CoxTimeVaryingFitter
from sklearn.metrics import average_precision_score, roc_auc_score

from metrics import harrell_c, uno_auc

parser = argparse.ArgumentParser()
parser.add_argument('--feats', required=True, help='adni_feats_<checkpoint>.npz written by extract.py')
parser.add_argument('--n_boot', type=int, default=200)

MCI, AD = 2, 3
Y = 365.25                     # days per year


def build(df):
    """Start-stop intervals (one per scan from the first MCI scan to conversion) and one row per subject."""
    rows, ends = [], []
    for sub, g in df.sort_values('dt', kind='stable').groupby('subject', sort=False):
        mci = g[g['diagnosis'] == MCI]
        if not len(mci):
            continue
        t0 = mci['dt'].min()
        if ((g['diagnosis'] == AD) & (g['dt'] <= t0)).any():
            continue
        ad = g[(g['diagnosis'] == AD) & (g['dt'] > t0)]
        conv = len(ad) > 0
        tend = ad['dt'].min() if conv else g['dt'].max()
        T = (tend - t0).days / Y
        vis = g[(g['dt'] >= t0) & ((g['dt'] < tend) if conv else True)]
        t = ((vis['dt'] - t0).dt.days / Y).to_numpy()
        ix = vis.index.to_numpy()
        for k in range(len(vis)):
            stop = t[k + 1] if k + 1 < len(vis) else T
            if stop > t[k]:
                rows.append({'subject': sub, 'start': t[k], 'stop': stop, 'idx': ix[k],
                             'event': int(conv and k + 1 == len(vis))})
        if T > 0:
            ends.append({'subject': sub, 'T': T, 'converts': int(conv), 'split': g['split'].iloc[0]})
    return pd.DataFrame(rows), pd.DataFrame(ends)


def load(fn):
    """npz of extract.py -> intervals (with radius, y1, y3, split) and the subjects (T, converts, split)."""
    d = np.load(fn)
    df = pd.DataFrame({c: d[c] for c in ('subject', 'date', 'diagnosis', 'split', 'y1', 'y3', 'radius')})
    df['dt'] = pd.to_datetime(df['date'], format='%d/%m/%Y', errors='coerce')
    bad = df['dt'].isna() | df['diagnosis'].isna()
    if bad.any():
        print(f'{os.path.basename(fn)}: {int(bad.sum())} scans without a date or diagnosis left out')
    df = df[~bad]
    iv, ends = build(df)
    iv['split'] = iv['subject'].map(dict(zip(ends['subject'], ends['split'])))
    for c in ('radius', 'y1', 'y3'):
        iv[c] = df.loc[iv['idx'], c].to_numpy()
    return iv, ends


def standardise(tr, evs, cols=('radius',)):
    cols = list(cols)
    mu, sd = tr[cols].mean(), tr[cols].std() + 1e-12

    def z(f):
        f = f.copy()
        f[cols] = (f[cols] - mu) / sd
        return f
    return z(tr), [z(f) for f in evs]


def fit(f):
    """Cox model on the radius; one interval per subject makes it an ordinary Cox model."""
    m = CoxTimeVaryingFitter(penalizer=0.0)
    m.fit(f[['subject', 'start', 'stop', 'event', 'radius']], id_col='subject', start_col='start', stop_col='stop',
          event_col='event')
    return m


def predict(m, f):
    f = f.copy()
    f['risk'] = np.asarray(m.predict_partial_hazard(f[['radius']])).reshape(-1)
    return f


def first(f, e):
    """The first MCI scan of each subject, followed to conversion or its last scan (stop = T, event = converts)."""
    g = f[f['start'] == 0].drop(columns=['stop', 'event']).merge(e[['subject', 'T', 'converts']], on='subject')
    return g.assign(stop=g['T'].astype(float), event=g['converts'].astype(int))


def scan_metrics(ev, ends, window, label):
    """Uno's AUC from the first MCI scan (the interval covering time 0) and per-scan ROC-AUC / PR-AUC."""
    cur = ev[(ev['start'] <= 0) & (ev['stop'] > 0)]
    d = cur.sort_values(['subject', 'start']).groupby('subject').tail(1)[['subject', 'risk']].merge(ends, on='subject')
    out = {"Uno's AUC": uno_auc(d['T'].to_numpy(dtype=float), d['converts'].to_numpy(dtype=int),
                                d['risk'].to_numpy(), window)}
    k = ev[label].notna().to_numpy()
    y, r = ev.loc[k, label].to_numpy().astype(int), ev.loc[k, 'risk'].to_numpy()
    ok = 0 < y.sum() < len(y)
    out['ROC-AUC'] = roc_auc_score(y, r) if ok else np.nan
    out['PR-AUC'] = average_precision_score(y, r) if ok else np.nan
    return out


def bootstrap(stat, n, n_boot):
    """stat(idx) on n_boot resamples idx of range(n) with replacement, seed 0."""
    rng = np.random.default_rng(0)
    return [stat(rng.integers(0, n, n)) for _ in range(n_boot)]


def cell(point, boot):
    b = np.asarray(boot, dtype=float)
    lo, hi = np.nanpercentile(b, [2.5, 97.5]) if np.isfinite(b).any() else (np.nan, np.nan)
    return f'{point:.3f} [{lo:.3f}-{hi:.3f}]'


def main():
    args = parser.parse_args()
    iv, ends = load(args.feats)
    sets = {sp: (iv[iv['split'] == sp].reset_index(drop=True), ends[ends['split'] == sp].reset_index(drop=True))
            for sp in ('train', 'test')}
    tr, tr_e = sets.pop('train')
    evals = {'ADNI test split': (*sets['test'], 1, 'y1')}
    aibl = os.path.join(os.path.dirname(args.feats),
                        os.path.basename(args.feats).replace('adni_feats_', 'aibl_feats_', 1))
    if aibl != args.feats and os.path.exists(aibl):
        evals['AIBL'] = (*load(aibl), 3, 'y3')
    else:
        print(f'no {aibl}: ADNI test split only')
    for title, (ev, e, *_) in [('ADNI train split', (tr, tr_e))] + list(evals.items()):
        print(f'{title}: {len(e)} subjects, {int(e["converts"].sum())} converters, {len(ev)} start-stop intervals')

    # start-stop Cox on every train scan; ordinary Cox on the train first MCI scans
    trs, ss = standardise(tr, [v[0] for v in evals.values()])
    m_ss = fit(trs)
    ftr, fv = standardise(first(tr, tr_e), [first(v[0], v[1]) for v in evals.values()])
    m_fv = fit(ftr)
    print(f'Cox coefficient of the standardised radius: start-stop {m_ss.params_["radius"]:+.4f}, '
          f'first MCI scan {m_fv.params_["radius"]:+.4f}')

    for (title, (_, e, window, label)), ev, g in zip(evals.items(), ss, fv):
        ev, g = predict(m_ss, ev), predict(m_fv, g).reset_index(drop=True)
        rows = {"Harrell's C": (harrell_c(g['T'], g['converts'], g['risk']),
                                bootstrap(lambda i: harrell_c(g['T'].to_numpy()[i], g['converts'].to_numpy()[i],
                                                              g['risk'].to_numpy()[i]), len(g), args.n_boot))}
        subs = e['subject'].to_numpy()
        groups = {s: x for s, x in ev.groupby('subject')}
        ends_of = e.set_index('subject')

        def resampled(i):
            draw = subs[i]          # a subject drawn twice enters twice, as two subjects
            evb = pd.concat([groups[s].assign(subject=f'{s}#{k}') for k, s in enumerate(draw) if s in groups],
                            ignore_index=True)
            eb = ends_of.loc[draw].reset_index().assign(subject=[f'{s}#{k}' for k, s in enumerate(draw)])
            return scan_metrics(evb, eb, window, label)
        point, boot = scan_metrics(ev, e, window, label), bootstrap(resampled, len(subs), args.n_boot)
        rows.update({k: (point[k], [b[k] for b in boot]) for k in point})

        print(f'\n{title} (Uno window {window} y, per-scan label {label}):')
        for k, (p, b) in rows.items():
            print(f'  {k:<12} {cell(p, b)}')


if __name__ == '__main__':
    main()
