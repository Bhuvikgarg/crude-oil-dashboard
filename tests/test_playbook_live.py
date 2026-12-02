"""The live trade tracker follows the backtest's rules, and the matched win rate blends correctly."""
import pandas as pd

from online_learner import LivePlaybook

SHORT = {'setup_type': 'EXHAUSTION BLOW-OFF FADE (SHORT)', 'bias': 'SHORT',
         'entry_min': 100.0, 'entry_max': 100.1, 'stop_loss': 101.0, 'target1': 99.0}


def bars(rows, start='2026-12-01 00:00'):
    idx = pd.date_range(start, periods=len(rows), freq='h', tz='UTC')
    return pd.DataFrame(rows, columns=['Open', 'High', 'Low', 'Close'], index=idx)


def run(tmp_path, rows):
    pb = LivePlaybook(str(tmp_path / 'live.json'))
    b = bars(rows)
    pb.observe(b.iloc[:1], SHORT, '0.5-1', now=b.index[0] + pd.Timedelta(minutes=30))   # signal on bar 0
    pb.observe(b, None, '0.5-1', now=b.index[-1] + pd.Timedelta(hours=1))
    return pb


def test_short_fills_then_hits_target(tmp_path):
    pb = run(tmp_path, [[99.8, 99.9, 99.7, 99.8],      # signal bar
                        [99.9, 100.2, 99.8, 100.1],    # fills at 100.0
                        [100.0, 100.1, 98.9, 99.0]])   # Target 1 99.0
    assert pb.counts(SHORT['setup_type']) == (1, 1, 980.0)


def test_stop_wins_a_tie(tmp_path):
    pb = run(tmp_path, [[99.8, 99.9, 99.7, 99.8],
                        [99.9, 100.2, 99.8, 100.1],
                        [100.0, 101.2, 98.8, 99.5]])   # stop and target in one bar -> stop
    n, wins, pnl = pb.counts(SHORT['setup_type'])
    assert (n, wins) == (1, 0) and pnl == -1020.0


def test_unfilled_order_is_not_a_trade(tmp_path):
    pb = run(tmp_path, [[99.0, 99.5, 98.8, 99.2]] * 8)  # never reaches the 100.0 entry
    assert pb.counts(SHORT['setup_type'])[0] == 0 and pb.open is None


def test_state_survives_restart(tmp_path):
    run(tmp_path, [[99.8, 99.9, 99.7, 99.8], [99.9, 100.2, 99.8, 100.1], [100.0, 100.1, 98.9, 99.0]])
    again = LivePlaybook(str(tmp_path / 'live.json'))
    assert again.counts(SHORT['setup_type'], '0.5-1')[0] == 1


def test_matched_rate_blends_small_band_toward_setup():
    from engine import AdvancedOilEngine
    e = AdvancedOilEngine.__new__(AdvancedOilEngine)
    e.playbook_live = None
    measured = {'win_rate': 0.4, 'expectancy_usd': 90.0,
                'by_rr': {'<0.5': {'n': 20, 'target1_hits': 12, 'expectancy_usd': -190.0, 'win_rate': 0.6}}}
    m = e._matched_win_rate('X', 0.3, measured)
    assert m['band'] == '<0.5'
    assert abs(m['win_rate'] - (12 + 30 * 0.4) / 50) < 1e-4          # 48%
    assert abs(m['expectancy_usd'] - (20 * -190 + 30 * 90) / 50) < 0.1  # -22 $
    assert m['skip'] is True and abs(m['breakeven_win_rate'] - 1 / 1.3) < 1e-3
