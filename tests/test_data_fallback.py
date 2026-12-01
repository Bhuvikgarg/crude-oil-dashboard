"""A ticker with no hourly data from Yahoo is filled from daily closes, without look-ahead."""
import numpy as np
import pandas as pd

import engine as E


class _FakeTicker:
    def __init__(self, t):
        pass

    def history(self, period, interval):
        idx = pd.DatetimeIndex(['2026-11-26', '2026-11-27', '2026-11-30'], tz='America/New_York')
        return pd.DataFrame({'Close': [40.0, 41.0, 43.0]}, index=idx)


def test_missing_hourly_ticker_uses_only_closes_that_already_existed(monkeypatch):
    monkeypatch.setattr(E.yf, 'Ticker', _FakeTicker)
    hours = pd.date_range('2026-11-30 13:00', periods=12, freq='h', tz='UTC')   # 08:00-19:00 New York
    cols = pd.MultiIndex.from_product([['Open', 'High', 'Low', 'Close', 'Volume'], ['CL=F', '^OVX']])
    df = pd.DataFrame(np.nan, index=hours, columns=cols)
    df[('Close', 'CL=F')] = 80.0
    out, quality = E.fill_missing_hourly(df, ['CL=F', '^OVX'])
    assert quality == {'CL=F': 'hourly', '^OVX': 'daily'}
    ovx = out[('Close', '^OVX')]
    session_end = pd.Timestamp('2026-11-30 16:15', tz='America/New_York').tz_convert('UTC')
    assert (ovx[ovx.index < session_end] == 41.0).all()     # before today's close: Friday's close
    assert (ovx[ovx.index >= session_end] == 43.0).all()    # after it: today's close
