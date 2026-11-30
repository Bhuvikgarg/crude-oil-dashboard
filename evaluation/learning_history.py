"""
Learning history: how the online models improve as they see more data.

Every learner here trains and tests at the same time ("prequential", test-then-train):
at each hourly bar it first PREDICTS with its current weights, and only learns from a bar
once that bar's outcome is known (4 bars later). So every score below is out-of-sample.

  * Online HAR (volatility): recursive least squares on [1, log vol over 1/4/24/96 bars,
    log OVX, hour sin/cos]. Starts from ZERO knowledge, so its learning curve is visible.
    A forgetting factor lambda < 1 lets old data fade so the weights can follow regime change.
  * Hedge (direction): pillar weights, from online_learning.run_hedge.
  * Online logistic regression (direction): from online_learning.run_sgd.

Compared against the static walk-forward HAR (retrained every 250 bars) and a naive
"same as the last 24 bars" forecast. lambda is chosen on DEV (before 2026-04-01);
the LOCKBOX (Apr-Nov 2026) is reported once.

Writes reports/learning_history.json (chart series + tables), reports/LEARNING_HISTORY.md
and reports/har_online_init.json (the end state, which the live server keeps updating).

Run: python -m evaluation.learning_history
"""
import json
import logging
import os

import numpy as np
import pandas as pd

from online_learner import RLS
from evaluation import metrics as M
from evaluation.backtest import _cl_frame, attach_outcomes
from evaluation.data_loader import CACHE_DIR, load_history
from evaluation.ml_models import build_features, walk_forward
from evaluation.online_learning import run_hedge, run_sgd
from evaluation.run_evaluation import REPORT_DIR
from evaluation.volatility import EPS, LAGS, har_features, log_rv_future, vol_report, log_rv_past

SPLIT = pd.Timestamp('2026-04-01', tz='UTC')
BURN_IN = 2000
H = 4
WINDOW = 500                      # rolling window for the learning curves
LAMBDAS = (1.0, 0.9995, 0.999, 0.998)
FEATURES = ['bias'] + [f'log_rv_{k}' for k in LAGS] + ['log_ovx', 'hour_sin', 'hour_cos']


def run_rls(X, y, bars, lam):
    """Prequential RLS with delayed labels. Returns predictions and the weight path."""
    n = len(X)
    rls = RLS(X.shape[1], lam)
    pred, W = np.full(n, np.nan), np.zeros((n, X.shape[1]))
    j = 0
    for t in range(n):
        while j < t and bars[j] + H <= bars[t]:     # outcome of row j is known at bar t
            if np.isfinite(y[j]) and np.isfinite(X[j]).all():
                rls.update(X[j], y[j])
            j += 1
        if np.isfinite(X[t]).all():
            pred[t] = rls.predict(X[t])             # predict BEFORE learning from bar t
        W[t] = rls.w
    return pred, W, rls


def rolling_r2(pred, truth, window=WINDOW):
    """Out-of-sample R^2 over a trailing window, relative to that window's own mean."""
    p, t = pd.Series(pred), pd.Series(truth)
    ok = p.notna() & t.notna()
    p, t = p.where(ok), t.where(ok)
    sse = ((t - p) ** 2).rolling(window, min_periods=window // 2).sum()
    sst = ((t - t.rolling(window, min_periods=window // 2).mean()) ** 2).rolling(window, min_periods=window // 2).sum()
    return 1 - sse / sst


def rolling_hit(score, ret, window=WINDOW):
    s, r = pd.Series(score), pd.Series(ret)
    ok = s.notna() & r.notna() & (s != 0)
    hit = ((s > 0) == (r > 0)).astype(float).where(ok)
    return hit.rolling(window, min_periods=window // 2).mean()


def safe_report(p, truth, naive, past_med, m):
    """vol_report, or empty fields when the model has no predictions in this block yet."""
    if not (m & p.notna() & truth.notna()).any():
        return {'r2': None, 'stormy_auc': None}
    return vol_report(p, truth, naive, past_med, m)


def thin(series_dict, times, every):
    idx = np.arange(0, len(times), every)
    out = {'t': [str(times[i])[:16] for i in idx]}
    for k, v in series_dict.items():
        v = np.asarray(v, float)
        out[k] = [None if not np.isfinite(v[i]) else round(float(v[i]), 4) for i in idx]
    return out


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    cl = _cl_frame(load_history()['macro_1h'])
    df = attach_outcomes(pd.read_pickle(os.path.join(CACHE_DIR, 'signals.pkl')), cl)
    r = np.log(cl['Close']).diff()
    times = df.time.to_numpy()
    bars = df.index.to_numpy()
    pos = np.arange(len(df))
    dev = (df.time < SPLIT).to_numpy() & (pos >= BURN_IN)
    lock = (df.time >= SPLIT).to_numpy()

    Hf = har_features(df, cl)
    X = np.column_stack([np.ones(len(df)), Hf.to_numpy(float)])
    y = log_rv_future(r, H).to_numpy()[df.index]
    ys = pd.Series(y, index=df.index)
    naive = Hf['log_rv_24']
    past_med = pd.Series(log_rv_past(r, H).rolling(500, min_periods=200).median().to_numpy()[df.index], index=df.index)

    # ---- 1. online HAR: choose lambda on DEV, report lockbox
    runs = {}
    for lam in LAMBDAS:
        p, W, rls = run_rls(X, y, bars, lam)
        ps = pd.Series(p, index=df.index)
        runs[lam] = (ps, W, rls, vol_report(ps, ys, naive, past_med, pd.Series(dev, index=df.index)),
                     vol_report(ps, ys, naive, past_med, pd.Series(lock, index=df.index)))
        logging.info('RLS lambda=%s  dev R2 %.3f  lockbox R2 %.3f', lam, runs[lam][3]['r2'], runs[lam][4]['r2'])
    best = max(LAMBDAS, key=lambda l: runs[l][3]['r2'])
    p_on, W_on, rls_on, dev_on, lock_on = runs[best]

    static = walk_forward(Hf, ys, H, 'reg')['ridge_regression']
    dev_st = vol_report(static, ys, naive, past_med, pd.Series(dev, index=df.index))
    lock_st = vol_report(static, ys, naive, past_med, pd.Series(lock, index=df.index))

    # ---- 2. direction learners
    hedge_score, hedge_W, _ = run_hedge(df, eta=0.01)
    F = build_features(df, cl)
    sgd_p, _, _ = run_sgd(df, F, eta0=0.001)
    sgd_score = (sgd_p - 0.5) * 200

    # ---- 3. learning curves
    curves = {
        'har_online_r2': rolling_r2(p_on.to_numpy(), y),
        'har_static_r2': rolling_r2(static.to_numpy(), y),
        'naive_r2': rolling_r2(naive.to_numpy(), y),
        'hedge_hit': rolling_hit(hedge_score.to_numpy(), df.fwd_ret_4.to_numpy()),
        'sgd_hit': rolling_hit(sgd_score.to_numpy(), df.fwd_ret_4.to_numpy()),
    }
    # cumulative out-of-sample R^2 of the online HAR since its cold start
    ok = np.isfinite(p_on.to_numpy()) & np.isfinite(y)
    err2 = np.where(ok, (y - p_on.to_numpy()) ** 2, 0).cumsum()
    ymean = np.where(ok, y, 0).cumsum() / np.maximum(ok.cumsum(), 1)
    tot2 = np.where(ok, (y - ymean) ** 2, 0).cumsum()
    curves['har_online_cum_r2'] = np.where(ok.cumsum() > 50, 1 - err2 / np.maximum(tot2, 1e-12), np.nan)
    # first-weeks zoom: absolute error of the cold-start model, smoothed
    curves['har_online_abs_err'] = pd.Series(np.abs(y - p_on.to_numpy())).rolling(100, min_periods=20).mean().to_numpy()

    every = max(1, len(df) // 400)
    weights = {f'w_{f}': W_on[:, i] for i, f in enumerate(FEATURES) if f != 'bias'}
    weights['w_persistence'] = W_on[:, 1:1 + len(LAGS)].sum(axis=1)
    hedge_w = {f'hedge_{k}': hedge_W[:, i] for i, k in enumerate(
        ['mtf_alignment', 'order_flow_vwap', 'crack_margin', 'brent_spread', 'usd_impact', 'equity_risk_on'])}

    # ---- 4. improvement by period (each block of ~2,000 hours)
    blocks = []
    edges = list(range(0, len(df), 2000)) + [len(df)]
    for a, b in zip(edges[:-1], edges[1:]):
        m = pd.Series((pos >= a) & (pos < b), index=df.index)
        vo, vs = safe_report(p_on, ys, naive, past_med, m), safe_report(static, ys, naive, past_med, m)
        hit = lambda s: float(((s[a:b] > 0) == (df.fwd_ret_4.to_numpy()[a:b] > 0))[np.isfinite(s[a:b]) & (s[a:b] != 0) & np.isfinite(df.fwd_ret_4.to_numpy()[a:b])].mean())
        blocks.append({'from': str(times[a])[:10], 'to': str(times[b - 1])[:10], 'updates_before': int(a),
                       'har_online_r2': vo['r2'], 'har_static_r2': vs['r2'], 'har_online_auc': vo['stormy_auc'],
                       'hedge_hit': round(hit(hedge_score.to_numpy()), 4),
                       'sgd_hit': round(hit(sgd_score.to_numpy()), 4) if b > BURN_IN else None})

    res = {
        'protocol': {'horizon_bars': H, 'window_bars': WINDOW, 'split': str(SPLIT), 'lambdas_tried': list(LAMBDAS),
                     'lambda_chosen_on_dev': best, 'features': FEATURES[1:], 'n_bars': int(len(df))},
        'online_har': {'dev': dev_on, 'lockbox': lock_on,
                       'by_lambda': {str(l): {'dev_r2': runs[l][3]['r2'], 'lockbox_r2': runs[l][4]['r2']} for l in LAMBDAS},
                       'final_weights': dict(zip(FEATURES, [round(float(v), 5) for v in rls_on.w]))},
        'static_har': {'dev': dev_st, 'lockbox': lock_st},
        'blocks': blocks,
        'series': thin({**curves, **weights, **hedge_w}, times, every),
    }
    json.dump(res, open(os.path.join(REPORT_DIR, 'learning_history.json'), 'w'), default=str)
    json.dump({'model': 'online HAR (recursive least squares)', 'lambda': best, 'features': FEATURES, 'eps': EPS,
               'lags': list(LAGS), 'horizon_bars': H, 'w': rls_on.w.tolist(), 'P': rls_on.P.tolist(),
               'updates': rls_on.updates, 'backtest_updates': rls_on.updates, 'trained_until': str(times[-1])[:16]},
              open(os.path.join(REPORT_DIR, 'har_online_init.json'), 'w'))
    write_markdown(res, os.path.join(REPORT_DIR, 'LEARNING_HISTORY.md'))
    logging.info('wrote reports/learning_history.json, LEARNING_HISTORY.md, har_online_init.json')
    return res


def write_markdown(res, path):
    o, s = res['online_har'], res['static_har']
    L = [
        '# Learning history: test-then-train over 2.4 years', '',
        'Every model predicts first and learns only after the outcome is known (4 hourly bars later), so every number is out-of-sample.', '',
        '## Volatility: online HAR (recursive least squares, starts from zero)', '',
        f"Forgetting factor chosen on DEV: **λ = {res['protocol']['lambda_chosen_on_dev']}** (tried {', '.join(map(str, res['protocol']['lambdas_tried']))}).", '',
        '| Model | DEV R² | LOCKBOX R² | LOCKBOX calm vs stormy | LOCKBOX AUC |', '|---|---|---|---|---|',
        f"| Online HAR (learns every hour) | {o['dev']['r2']} | {o['lockbox']['r2']} | {o['lockbox']['stormy_vs_calm_accuracy']} | {o['lockbox']['stormy_auc']} |",
        f"| Static HAR (walk-forward, retrained every 250 h) | {s['dev']['r2']} | {s['lockbox']['r2']} | {s['lockbox']['stormy_vs_calm_accuracy']} | {s['lockbox']['stormy_auc']} |",
        '', '## Improvement by period', '',
        '| Period | Updates before | Online HAR R² | Static HAR R² | Online HAR AUC | Hedge hit | Online LR hit |', '|---|---|---|---|---|---|---|',
    ]
    for b in res['blocks']:
        L.append(f"| {b['from']} → {b['to']} | {b['updates_before']:,} | {b['har_online_r2']} | {b['har_static_r2']} | {b['har_online_auc']} | {b['hedge_hit']} | {b['sgd_hit'] if b['sgd_hit'] is not None else '—'} |")
    L += ['', '## Final online HAR weights (raw log scale)', '',
          ' · '.join(f'{k} {v}' for k, v in o['final_weights'].items())]
    open(path, 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
