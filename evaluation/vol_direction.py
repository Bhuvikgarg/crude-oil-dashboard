"""Herrera-style success ratio: does the HAR forecast get the DIRECTION of volatility right
(next window more or less volatile than the window just ended)? Same walk-forward as evaluation/volatility.py."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation import volatility as V
from evaluation.backtest import _cl_frame, attach_outcomes
from evaluation.ml_models import walk_forward

def pt_test(pred_up, true_up):
    n = len(pred_up); p = true_up.mean(); q = pred_up.mean(); sr = (pred_up == true_up).mean()
    p_star = p * q + (1 - p) * (1 - q)
    var_sr = p_star * (1 - p_star) / n
    var_ps = ((2 * p - 1) ** 2 * q * (1 - q) + (2 * q - 1) ** 2 * p * (1 - p) + 4 * p * q * (1 - p) * (1 - q) / n) / n
    from scipy import stats
    z = (sr - p_star) / np.sqrt(var_sr - var_ps)
    return sr, p_star, 1 - stats.norm.cdf(z)

cl = _cl_frame(V.load_history()['macro_1h'])
df = attach_outcomes(pd.read_pickle(os.path.join(V.CACHE_DIR, 'signals.pkl')), cl)
r = np.log(cl['Close']).diff()
pos = np.arange(len(df))
dev = pd.Series((df.time < V.SPLIT).to_numpy() & (pos >= V.BURN_IN), index=df.index)
lock = pd.Series((df.time >= V.SPLIT).to_numpy(), index=df.index)
H = V.har_features(df, cl)
for h in (4, 24):
    y = pd.Series(V.log_rv_future(r, h).to_numpy()[df.index], index=df.index)
    cur = pd.Series(V.log_rv_past(r, h).to_numpy()[df.index], index=df.index)
    har = walk_forward(H, y, h, 'reg')['ridge_regression']
    for nm, msk in (('development', dev), ('lockbox', lock)):
        m = msk & har.notna() & y.notna() & cur.notna()
        m_nov = m & (y != cur)
        pu, tu = (har[m_nov] > cur[m_nov]).to_numpy(), (y[m_nov] > cur[m_nov]).to_numpy()
        sr, ps, p = pt_test(pu, tu)
        # non-overlapping subsample (every h-th hour) for an honest p-value
        idx = np.arange(len(pu))[::h]
        sr2, ps2, p2 = pt_test(pu[idx], tu[idx])
        print(f"h={h:2d} {nm:12s} n={len(pu):5d} success ratio={sr:.1%} (chance {ps:.1%}, PT p={p:.2g}) | non-overlapping n={len(idx)} SR={sr2:.1%} p={p2:.2g}")

print('--- naive mean-reversion rule: next window is calmer if the last one was above its 500-hour median')
for h in (4, 24):
    y = pd.Series(V.log_rv_future(r, h).to_numpy()[df.index], index=df.index)
    cur = pd.Series(V.log_rv_past(r, h).to_numpy()[df.index], index=df.index)
    med = cur.rolling(500, min_periods=200).median().shift(1)
    for nm, msk in (('development', dev), ('lockbox', lock)):
        m = msk & y.notna() & cur.notna() & med.notna() & (y != cur)
        pu, tu = (cur[m] < med[m]).to_numpy(), (y[m] > cur[m]).to_numpy()
        print(f"h={h:2d} {nm:12s} naive success ratio={(pu == tu).mean():.1%}")
