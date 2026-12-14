"""Harrell's C and Uno's time-dependent AUC; higher risk = earlier event."""
import numpy as np


def harrell_c(time, event, risk):
    """Over the pairs (i, j) with an event at i and time_i < time_j: the share with risk_i > risk_j (ties count 1/2)."""
    time, event, risk = (np.asarray(a, dtype=float).reshape(-1) for a in (time, event, risk))
    i = event == 1
    comparable = time[i][:, None] < time[None, :]
    concordant = (risk[i][:, None] > risk[None, :]) + 0.5 * (risk[i][:, None] == risk[None, :])
    n = comparable.sum()
    return float((concordant * comparable).sum() / n) if n > 0 else np.nan


def km_step(time, event):
    """Kaplan-Meier estimate of P(T > t) as step arrays (times, surv); surv[k] holds on [times[k], times[k + 1])."""
    time = np.asarray(time, dtype=float).reshape(-1)
    event = np.asarray(event, dtype=int).reshape(-1)
    uniq = np.unique(time)
    surv = np.empty(len(uniq), dtype=float)
    s = 1.0
    for k, u in enumerate(uniq):
        n_at_risk = int(np.sum(time >= u))
        d = int(np.sum((time == u) & (event == 1)))
        if n_at_risk > 0 and d > 0:
            s *= 1.0 - d / n_at_risk
        surv[k] = s
    return uniq, surv


def left_limit(times, values, query):
    """Left limit of a right-continuous step function at query; 1.0 before the first knot."""
    query = np.atleast_1d(np.asarray(query, dtype=float))
    idx = np.searchsorted(times, query, side='left') - 1
    out = np.ones(len(query), dtype=float)
    ok = idx >= 0
    out[ok] = np.asarray(values, dtype=float)[idx[ok]]
    return out


def uno_auc(time, event, risk, t_eval):
    """IPCW time-dependent AUC at horizon t_eval (Uno et al. 2007). Cases: event at or before t_eval, each weighted
    by 1 / G(T_i-), G = Kaplan-Meier of the censoring on the same sample; controls: event-free beyond t_eval.
    Subjects censored before t_eval are neither."""
    time = np.asarray(time, dtype=float).reshape(-1)
    event = np.asarray(event, dtype=int).reshape(-1)
    risk = np.asarray(risk, dtype=float).reshape(-1)
    g_times, g_surv = km_step(time, 1 - event)

    is_case = (time <= t_eval) & (event == 1)
    is_ctrl = time > t_eval
    if not is_case.any() or not is_ctrl.any():
        return np.nan

    w = 1.0 / np.clip(left_limit(g_times, g_surv, time[is_case]), 1e-12, None)
    r_case = risk[is_case][:, None]
    r_ctrl = risk[is_ctrl][None, :]
    comparison = (r_case > r_ctrl).astype(float) + 0.5 * (r_case == r_ctrl)
    num = float((w[:, None] * comparison).sum())
    den = float(w.sum() * is_ctrl.sum())
    return num / den if den > 0 else np.nan
