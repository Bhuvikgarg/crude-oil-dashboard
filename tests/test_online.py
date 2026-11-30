"""Hedge update rule and the live learner's delayed-feedback logic."""
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from online_learner import Hedge, LiveHedge, PILLARS


def test_hedge_rewards_the_right_expert():
    h = Hedge(eta=0.5, alpha=0.0, weights=[1, 1, 1, 1, 1, 1])
    x = np.array([1, -1, 0, 0, 0, 0], float)          # expert 0 says up, expert 1 says down
    for _ in range(10):
        h.update(x, 1.0)                                # price went up
    assert h.w[0] > h.w[2] > h.w[1]
    assert abs(h.w.sum() - 1) < 1e-9


def test_fixed_share_keeps_every_weight_alive():
    h = Hedge(eta=5.0, alpha=0.05, weights=[1, 1, 1, 1, 1, 1])
    for _ in range(200):
        h.update(np.array([1, -1, -1, -1, -1, -1], float), 1.0)
    assert h.w.min() >= 0.05 / 6 - 1e-12


def test_live_learner_only_learns_after_outcome_exists(tmp_path):
    init = tmp_path / 'init.json'
    json.dump({'eta': 0.5, 'alpha': 0.0, 'weights': [1] * 6, 'updates': 0, 'history': []}, open(init, 'w'))
    lh = LiveHedge(str(tmp_path / 'state.json'), str(init))
    pillars = {k: 0.0 for k in PILLARS}
    pillars['mtf_alignment'] = 100.0                   # one pillar votes "up"
    idx = pd.date_range('2026-01-05 10:00', periods=3, freq='h', tz='UTC')
    now = datetime(2026, 1, 5, 13, 0, tzinfo=timezone.utc)
    lh.observe(pd.Series([70.0, 70.5, 71.0], index=idx), pillars, now=now)
    assert lh.h.updates == 0 and len(lh.pending) == 1   # call recorded, outcome not known yet
    idx2 = pd.date_range('2026-01-05 10:00', periods=7, freq='h', tz='UTC')
    later = datetime(2026, 1, 5, 17, 0, tzinfo=timezone.utc)
    lh.observe(pd.Series([70, 70.5, 71, 71.5, 72, 72.5, 73.0], index=idx2), pillars, now=later)
    assert lh.h.updates == 1                            # 4 bars later the outcome exists -> one update
    assert lh.h.w[0] == lh.h.w.max()                    # the pillar that called "up" gained weight


def test_live_scoreboard_counts_calls_before_learning(tmp_path):
    init = tmp_path / 'init.json'
    json.dump({'eta': 0.5, 'alpha': 0.0, 'weights': [1] * 6, 'updates': 0, 'history': []}, open(init, 'w'))
    lh = LiveHedge(str(tmp_path / 'state.json'), str(init))
    pillars = {k: 0.0 for k in PILLARS}
    pillars['mtf_alignment'] = 100.0                   # learned score > 0 -> calls "up"
    idx = pd.date_range('2026-01-05 10:00', periods=3, freq='h', tz='UTC')
    lh.observe(pd.Series([70.0, 70.5, 71.0], index=idx), pillars,
               now=datetime(2026, 1, 5, 13, 0, tzinfo=timezone.utc), engine_score=-20.0)   # engine calls "down"
    idx2 = pd.date_range('2026-01-05 10:00', periods=7, freq='h', tz='UTC')
    lh.observe(pd.Series([70, 70.5, 71, 71.5, 72, 72.5, 73.0], index=idx2), pillars,
               now=datetime(2026, 1, 5, 17, 0, tzinfo=timezone.utc))
    r = lh.live_report()
    assert r['n'] == 1 and r['learned_hits'] == 1 and r['engine_hits'] == 0   # price rose: learned right, engine wrong
    assert 0 < r['progress'] < 1


def test_rls_recovers_a_known_linear_rule():
    from online_learner import RLS
    rng = np.random.default_rng(0)
    true_w = np.array([0.5, -2.0, 3.0])
    rls = RLS(3, lam=1.0)
    for _ in range(500):
        x = np.r_[1.0, rng.normal(size=2)]
        rls.update(x, float(true_w @ x))
    assert np.allclose(rls.w, true_w, atol=1e-3)


def test_online_har_learns_only_after_the_4_bars_close(tmp_path):
    from online_learner import LiveOnlineHAR
    feats = ['bias', 'log_rv_1', 'log_rv_4', 'log_rv_24', 'log_rv_96', 'log_ovx', 'hour_sin', 'hour_cos']
    init = tmp_path / 'init.json'
    json.dump({'lambda': 1.0, 'features': feats, 'eps': 1e-5, 'horizon_bars': 4, 'w': [0.0] * 8,
               'P': (np.eye(8) * 1000).tolist(), 'updates': 0}, open(init, 'w'))
    m = LiveOnlineHAR(str(tmp_path / 'state.json'), str(init))
    f = {k: 0.1 for k in feats[1:]}
    idx = pd.date_range('2026-01-05 10:00', periods=3, freq='h', tz='UTC')
    m.observe(pd.Series([70.0, 70.2, 70.1], index=idx), f, -5.0, now=datetime(2026, 1, 5, 13, tzinfo=timezone.utc))
    assert m.rls.updates == 0 and len(m.pending) == 1          # prediction stored, answer not known yet
    idx2 = pd.date_range('2026-01-05 10:00', periods=9, freq='h', tz='UTC')
    m.observe(pd.Series([70.0, 70.2, 70.1, 70.4, 70.3, 70.6, 70.5, 70.7, 70.8], index=idx2), f, -5.0,
              now=datetime(2026, 1, 5, 19, tzinfo=timezone.utc))
    assert m.rls.updates == 1 and m.live['n'] == 1             # 4 later bars closed -> scored, then learned
