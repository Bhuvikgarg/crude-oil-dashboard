"""
Self-learning pillar weights with the Hedge algorithm (online learning).

Each of the engine's six sentiment pillars is treated as an "expert" that votes on
where WTI will be 4 hourly bars later (its pillar value / 100, in [-1, +1]).
After each outcome becomes known, every expert's weight is multiplied by
exp(-eta * loss), so pillars that were right gain influence and pillars that were
wrong lose it (Freund & Schapire, 1997). A small "fixed share" alpha mixes some
weight back to every pillar so the learner can follow a market whose regime
changes (Herbster & Warmuth, 1998).

Delayed feedback: a 4-hour call can only be scored 4 bars later, so an update
always uses a prediction made at least 4 bars ago. The learner never sees the
outcome of a call before that outcome exists.

Used in two places:
  * evaluation/online_learning.py  replays it hour by hour on 2.4 years of history
  * engine.py                      keeps learning live, every hourly refresh
This module has no project imports, so both can use it without circular imports.
"""
import json
import math
import os
import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd

PILLARS = ['mtf_alignment', 'order_flow_vwap', 'crack_margin', 'brent_spread', 'usd_impact', 'equity_risk_on']
PILLAR_NAMES = {
    'mtf_alignment': 'Multi-timeframe EMA alignment',
    'order_flow_vwap': 'Order flow / VWAP distance',
    'crack_margin': 'Refining crack margin',
    'brent_spread': 'Brent–WTI spread',
    'usd_impact': 'US dollar (DXY) pressure',
    'equity_risk_on': 'S&P 500 risk appetite',
}
HAND_WEIGHTS = np.array([25, 20, 15, 15, 10, 10], dtype=float)   # engine.py weights (OVX pillar has no breakdown value)
HORIZON = 4
NEEDED_NONOVERLAP = 764      # calls needed to tell a 54.5% hit rate from 50% (80% power), see forward_test/PREREGISTRATION.md
BARS_PER_DAY = 16.4          # average hourly WTI bars per calendar day (1,495 bars in 91 days)


def experts_from(pillars):
    """Pillar dict (engine breakdown, -100..100) -> expert predictions in [-1, 1]."""
    return np.clip(np.array([float(pillars[k]) for k in PILLARS]) / 100.0, -1.0, 1.0)


class Hedge:
    def __init__(self, eta=0.05, alpha=0.01, weights=None):
        w = np.array(HAND_WEIGHTS if weights is None else weights, dtype=float)
        self.w = w / w.sum()
        self.eta, self.alpha = float(eta), float(alpha)
        self.updates = 0

    def score(self, x):
        """Learned composite in [-100, 100], same scale as the engine's sentiment score."""
        return float(np.dot(self.w, x) * 100.0)

    def update(self, x, y):
        """x: expert predictions made 4 bars ago; y: +1 if price rose since then, else -1."""
        loss = (x - y) ** 2 / 4.0                       # squared loss scaled to [0, 1]
        w = self.w * np.exp(-self.eta * loss)
        w = w / w.sum()
        self.w = (1 - self.alpha) * w + self.alpha / len(w)   # fixed share
        self.updates += 1


class LiveHedge:
    """Hedge learner that persists its state and learns from the live hourly refresh."""

    def __init__(self, state_path, init_path):
        self.state_path, self.lock = state_path, threading.Lock()
        path = state_path if os.path.exists(state_path) else init_path
        with open(path) as f:
            s = json.load(f)
        self.h = Hedge(s['eta'], s['alpha'], s['weights'])
        self.h.updates = s.get('updates', 0)
        self.backtest_updates = s.get('backtest_updates', self.h.updates)
        self.pending = s.get('pending', [])
        self.history = s.get('history', [])
        self.last_update = s.get('last_update')
        self.trained_until = s.get('trained_until')
        # live scoreboard: calls resolved since this server started learning (test-then-train)
        self.live = s.get('live', {'n': 0, 'learned_hits': 0, 'engine_hits': 0, 'since': None, 'last': None})

    @classmethod
    def load(cls, root):
        init = os.path.join(root, 'reports', 'online_state_init.json')
        if not os.path.exists(init):
            return None
        return cls(os.path.join(root, 'state', 'online_state.json'), init)

    def _save(self):
        os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        tmp = self.state_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump({'eta': self.h.eta, 'alpha': self.h.alpha, 'weights': self.h.w.tolist(), 'updates': self.h.updates,
                       'backtest_updates': self.backtest_updates, 'pending': self.pending[-200:],
                       'history': self.history[-400:], 'last_update': self.last_update,
                       'trained_until': self.trained_until, 'live': self.live}, f)
        os.replace(tmp, self.state_path)

    def observe(self, close_series, pillars, now=None, engine_score=None):
        """
        close_series: WTI hourly closes indexed by bar CLOSE time (UTC, tz-aware pandas index).
        pillars: the latest engine breakdown dict.
        1) resolves pending calls whose 4-bar outcome is now known and updates the weights,
        2) records the latest bar's call as pending.
        """
        now = now or datetime.now(timezone.utc)
        idx = close_series.index
        with self.lock:
            changed = False
            keep = []
            for p in self.pending:
                t = p['bar_close']
                matches = np.where(idx.strftime('%Y-%m-%d %H:%M') == t)[0]
                if len(matches) and matches[0] + HORIZON < len(idx) and idx[matches[0] + HORIZON].to_pydatetime() <= now:
                    fut = float(close_series.iloc[matches[0] + HORIZON])
                    y = 1.0 if fut > p['price'] else -1.0
                    if 'ls' in p:                       # score live calls BEFORE learning from them
                        lv = self.live
                        lv['n'] += 1
                        lv['learned_hits'] += int((p['ls'] > 0) == (y > 0))
                        if p.get('es') is not None:
                            lv['engine_hits'] += int((p['es'] > 0) == (y > 0))
                        lv['since'] = lv['since'] or t
                        lv['last'] = t
                    self.h.update(np.array(p['x']), y)
                    self.last_update = now.strftime('%Y-%m-%d %H:%M UTC')
                    self.trained_until = t
                    self.history.append({'t': t, 'w': [round(v, 4) for v in self.h.w]})
                    changed = True
                elif (now - datetime.strptime(t, '%Y-%m-%d %H:%M').replace(tzinfo=timezone.utc)).days < 5:
                    keep.append(p)                      # not resolvable yet; drop if older than 5 days
                else:
                    changed = True
            self.pending = keep
            latest = idx[-1].strftime('%Y-%m-%d %H:%M')
            if all(p['bar_close'] != latest for p in self.pending) and (self.trained_until is None or latest > self.trained_until):
                self.pending.append({'bar_close': latest, 'price': float(close_series.iloc[-1]),
                                     'x': [round(v, 4) for v in experts_from(pillars)],
                                     'ls': round(self.h.score(experts_from(pillars)), 2),
                                     'es': None if engine_score is None else round(float(engine_score), 2)})
                changed = True
            if changed:
                self._save()

    def summary(self, pillars):
        x = experts_from(pillars)
        s = self.h.score(x)
        hand = HAND_WEIGHTS / HAND_WEIGHTS.sum()
        return {
            'algorithm': 'Hedge (multiplicative weights) with fixed share',
            'eta': self.h.eta, 'alpha': self.h.alpha,
            'pillars': [{'key': k, 'name': PILLAR_NAMES[k], 'hand_weight': round(float(hand[i]), 4),
                         'learned_weight': round(float(self.h.w[i]), 4), 'vote': round(float(x[i]) * 100, 1)}
                        for i, k in enumerate(PILLARS)],
            'learned_score': round(s, 1),
            'learned_call': 'BULL' if s >= 15 else 'BEAR' if s <= -15 else 'NEUTRAL',
            'updates_total': self.h.updates, 'updates_live': self.h.updates - self.backtest_updates,
            'pending': len(self.pending), 'last_update': self.last_update, 'trained_until': self.trained_until,
            'history': self.history[-60:],
            'live': self.live_report(),
        }

    def live_report(self):
        lv = self.live
        n = lv['n']
        nonoverlap = n / HORIZON
        remaining = max(0.0, NEEDED_NONOVERLAP - nonoverlap)
        return {
            'n': n, 'learned_hits': lv['learned_hits'], 'engine_hits': lv['engine_hits'],
            'learned_rate': round(lv['learned_hits'] / n, 4) if n else None,
            'engine_rate': round(lv['engine_hits'] / n, 4) if n else None,
            'since': lv['since'], 'last': lv['last'],
            'nonoverlap': round(nonoverlap, 1), 'needed_nonoverlap': NEEDED_NONOVERLAP,
            'progress': round(min(1.0, nonoverlap / NEEDED_NONOVERLAP), 4),
            'days_remaining_if_always_on': round(remaining * HORIZON / BARS_PER_DAY),
        }


# ---------------------------------------------------------------------------
# Online volatility model: HAR fitted by recursive least squares
# ---------------------------------------------------------------------------
class RLS:
    """Recursive least squares with a forgetting factor: exact online linear regression.
    lam = 1 remembers everything; lam = 0.999 gives roughly a 1,000-update memory."""

    def __init__(self, n, lam=1.0, delta=1000.0, w=None, P=None):
        self.lam = float(lam)
        self.w = np.zeros(n) if w is None else np.asarray(w, float)
        self.P = np.eye(n) * delta if P is None else np.asarray(P, float)
        self.updates = 0

    def predict(self, x):
        return float(self.w @ x)

    def update(self, x, y):
        Px = self.P @ x
        k = Px / (self.lam + x @ Px)
        self.w = self.w + k * (y - self.w @ x)
        self.P = (self.P - np.outer(k, Px)) / self.lam
        self.P = (self.P + self.P.T) / 2           # keep it symmetric (numerical hygiene)
        self.updates += 1


class LiveOnlineHAR:
    """
    The HAR volatility model, learning live. Every refresh it predicts the log realised
    volatility of the next 4 hourly bars; once those 4 bars have closed, it scores that
    prediction (and the frozen model's) and updates its input weights by RLS.
    Starts from the state reached after replaying 2.4 years (reports/har_online_init.json).
    """

    def __init__(self, state_path, init_path):
        self.state_path, self.lock = state_path, threading.Lock()
        path = state_path if os.path.exists(state_path) else init_path
        with open(path) as f:
            s = json.load(f)
        self.features, self.eps, self.h = s['features'], s['eps'], s['horizon_bars']
        self.rls = RLS(len(self.features), s['lambda'], w=s['w'], P=s['P'])
        self.rls.updates = s.get('updates', 0)
        self.backtest_updates = s.get('backtest_updates', self.rls.updates)
        self.pending = s.get('pending', [])
        self.history = s.get('history', [])
        self.live = s.get('live', {'n': 0, 'abs_err_online': 0.0, 'abs_err_static': 0.0, 'since': None, 'last': None})
        self.trained_until = s.get('trained_until')
        self.last_update = s.get('last_update')
        self.current = None

    @classmethod
    def load(cls, root):
        init = os.path.join(root, 'reports', 'har_online_init.json')
        if not os.path.exists(init):
            return None
        return cls(os.path.join(root, 'state', 'har_online_state.json'), init)

    def _save(self):
        os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        tmp = self.state_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump({'model': 'online HAR (recursive least squares)', 'lambda': self.rls.lam, 'features': self.features,
                       'eps': self.eps, 'horizon_bars': self.h, 'w': self.rls.w.tolist(), 'P': self.rls.P.tolist(),
                       'updates': self.rls.updates, 'backtest_updates': self.backtest_updates,
                       'pending': self.pending[-200:], 'history': self.history[-400:], 'live': self.live,
                       'trained_until': self.trained_until, 'last_update': self.last_update}, f)
        os.replace(tmp, self.state_path)

    def observe(self, close, feats, static_log_rv, now=None):
        """
        close: WTI hourly closes (pandas Series, time index); feats: dict of HAR inputs for the
        latest bar (same names as training); static_log_rv: the frozen model's forecast.
        """
        now = now or datetime.now(timezone.utc)
        keys = list(close.index.strftime('%Y-%m-%d %H:%M'))
        pos = {k: i for i, k in enumerate(keys)}
        r = np.log(close.to_numpy(float))
        r = np.diff(r)                                   # r[i-1] = return INTO bar i
        n = len(keys)
        x_now = np.array([1.0] + [float(feats[f]) for f in self.features[1:]])
        with self.lock:
            changed, keep = False, []
            for p in self.pending:
                i = pos.get(p['bar'])
                # target = realised vol of the 4 bars AFTER bar i; the newest bar may still be forming
                if i is not None and i + self.h <= n - 2:
                    y = math.log(math.sqrt(float(np.mean(r[i:i + self.h] ** 2))) + self.eps)
                    lv = self.live
                    lv['n'] += 1
                    lv['abs_err_online'] += abs(y - p['pred'])
                    if p.get('static') is not None:
                        lv['abs_err_static'] += abs(y - p['static'])
                    lv['since'] = lv['since'] or p['bar']
                    lv['last'] = p['bar']
                    self.rls.update(np.array(p['x']), y)       # learn only after the outcome exists
                    self.trained_until = p['bar']
                    self.last_update = now.strftime('%Y-%m-%d %H:%M UTC')
                    self.history.append({'t': p['bar'], 'w': [round(v, 5) for v in self.rls.w]})
                    changed = True
                elif i is None and (now - datetime.strptime(p['bar'], '%Y-%m-%d %H:%M').replace(tzinfo=timezone.utc)).days >= 5:
                    changed = True                              # fell out of the data window: drop
                else:
                    keep.append(p)
            self.pending = keep
            pred = self.rls.predict(x_now)
            self.current = {'pred': pred, 'feats': x_now.tolist()}
            latest = keys[-1]
            if all(p['bar'] != latest for p in self.pending):
                self.pending.append({'bar': latest, 'x': [round(v, 6) for v in x_now], 'pred': round(pred, 6),
                                     'static': None if static_log_rv is None else round(float(static_log_rv), 6)})
                changed = True
            if changed:
                self._save()

    def summary(self, price):
        pred = self.current['pred'] if self.current else None
        rv_bar = max(math.exp(pred) - self.eps, 0.0) if pred is not None else None
        lv = self.live
        return {
            'algorithm': 'Recursive least squares (online HAR)', 'lambda': self.rls.lam,
            'expected_move_usd': round(price * rv_bar * math.sqrt(self.h), 2) if rv_bar is not None else None,
            'expected_move_pct': round(rv_bar * math.sqrt(self.h) * 100, 2) if rv_bar is not None else None,
            'weights': {f: round(float(w), 4) for f, w in zip(self.features, self.rls.w)},
            'updates_total': self.rls.updates, 'updates_live': self.rls.updates - self.backtest_updates,
            'pending': len(self.pending), 'last_update': self.last_update, 'trained_until': self.trained_until,
            'live': {'n': lv['n'], 'since': lv['since'],
                     'mae_online': round(lv['abs_err_online'] / lv['n'], 4) if lv['n'] else None,
                     'mae_static': round(lv['abs_err_static'] / lv['n'], 4) if lv['n'] else None},
            'history': self.history[-60:],
        }


class LivePlaybook:
    """
    Keeps measuring the trade plan's win rate on live data, with the exact rules of the backtest
    (evaluation/backtest.simulate_trades): limit entry that must fill within 6 hourly bars, then
    Target 1 or the stop within 24 bars (stop wins a same-bar tie, only the stop counts on the fill
    bar), exit at the close otherwise, 2 ticks of cost, one trade at a time. Every resolved trade
    is added to the backtest's count for its setup and reward : risk band, so the measured win
    rate on the dashboard keeps correcting itself as real outcomes arrive.
    """
    FILL_WINDOW, MAX_HOLD, COST, MULT = 6, 24, 0.02, 1000

    def __init__(self, state_path):
        self.state_path, self.lock = state_path, threading.Lock()
        s = {}
        if os.path.exists(state_path):
            try:
                with open(state_path) as f:
                    s = json.load(f)
            except (OSError, ValueError):
                s = {}
        self.open = s.get('open')
        self.trades = s.get('trades', [])
        self.last_signal = s.get('last_signal')

    @classmethod
    def load(cls, root):
        return cls(os.path.join(root, 'state', 'playbook_live.json'))

    def _save(self):
        os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        tmp = self.state_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump({'open': self.open, 'trades': self.trades[-5000:], 'last_signal': self.last_signal}, f)
        os.replace(tmp, self.state_path)

    def counts(self, setup_type, band=None):
        """(trades, Target-1 wins, total $) resolved live for a setup, optionally one reward : risk band."""
        g = [t for t in self.trades if t['setup_type'] == setup_type and (band is None or t['band'] == band)]
        return len(g), sum(1 for t in g if t['outcome'] == 'TARGET1'), round(sum(t['pnl_usd'] for t in g), 1)

    def _resolve(self, bars):
        """Advance the open trade through completed bars. Returns True if anything changed."""
        o = self.open
        after = bars[bars.index > pd.Timestamp(o['signal_bar'])]
        if after.empty:
            return False
        short = o['side'] == 'SHORT'
        if o.get('fill_bar') is None:
            for ts, b in after.iloc[:self.FILL_WINDOW].iterrows():
                if (short and b.High >= o['entry']) or (not short and b.Low <= o['entry']):
                    o['fill_bar'] = str(ts)
                    o['fill_px'] = float(max(b.Open, o['entry']) if short else min(b.Open, o['entry']))
                    break
            if o.get('fill_bar') is None:
                if len(after) >= self.FILL_WINDOW:      # never filled: not a trade, not counted
                    self.open = None
                    return True
                return False
        held = bars[bars.index >= pd.Timestamp(o['fill_bar'])].iloc[:self.MAX_HOLD]
        outcome, exit_px = None, None
        for k, (ts, b) in enumerate(held.iterrows()):
            if (short and b.High >= o['stop']) or (not short and b.Low <= o['stop']):
                outcome, exit_px = 'STOP', float(max(b.Open, o['stop']) if short else min(b.Open, o['stop']))
                break
            if k > 0 and ((short and b.Low <= o['target1']) or (not short and b.High >= o['target1'])):
                outcome, exit_px = 'TARGET1', float(o['target1'])
                break
        if outcome is None:
            if len(held) < self.MAX_HOLD:
                return False                              # still running
            outcome, exit_px = 'TIMEOUT', float(held.Close.iloc[-1])
        pnl = (o['fill_px'] - exit_px) if short else (exit_px - o['fill_px'])
        self.trades.append({'signal_bar': o['signal_bar'], 'setup_type': o['setup_type'], 'band': o['band'],
                            'outcome': outcome, 'pnl_usd': round((pnl - self.COST) * self.MULT, 1)})
        self.open = None
        return True

    def observe(self, bars, setup, band, now=None):
        """
        bars: hourly CL OHLC indexed by bar START (UTC). setup: the engine's trade_setup.
        Resolves the open trade on completed bars, then opens a new one from the current plan.
        """
        now = pd.Timestamp(now or datetime.now(timezone.utc))
        with self.lock:
            changed = False
            done = bars[bars.index + pd.Timedelta(hours=1) <= now]
            if self.open is not None:
                changed = self._resolve(done)
            if self.open is None and setup and len(bars):
                sig = str(bars.index[-1])
                side = 'SHORT' if setup.get('bias') == 'SHORT' else 'LONG'
                entry = setup['entry_min'] if side == 'SHORT' else setup['entry_max']
                stop, t1 = setup['stop_loss'], setup['target1']
                ok = (stop < entry < t1) if side == 'LONG' else (t1 < entry < stop)
                if ok and sig != self.last_signal:
                    self.open = {'signal_bar': sig, 'setup_type': setup['setup_type'], 'side': side, 'band': band,
                                 'entry': float(entry), 'stop': float(stop), 'target1': float(t1), 'fill_bar': None}
                    self.last_signal = sig
                    changed = True
            if changed:
                self._save()
            return changed
