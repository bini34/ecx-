"""D04 regression checks of information sets, not target/split leakage tests."""
import numpy as np
import pandas as pd
import pytest

from src.data_preprocessing import build_daily_observations
from src.feature_engineering import (
    CUTOFF, INSTRUMENT_FEATURES, REQUIRED_FEATURES, compute_rsi, engineer_features,
)


def observations(prices=None, *, warehouse='Hawassa', year=2017, dates=None, volumes=None):
    prices = list(range(100, 145)) if prices is None else list(prices)
    dates = pd.date_range('2025-01-01', periods=len(prices)) if dates is None else dates
    volumes = [1.0] * len(prices) if volumes is None else volumes
    raw = pd.DataFrame({
        'Trade Date': dates, 'Commodity Name': 'Local Coffee',
        'Description': 'Local Washed Sidama 2', 'Symbol': 'LWSD2',
        'Closing Price Birr per feresula': prices, 'Trade Volume in Ton': volumes,
        'Warehouse': warehouse, 'Production Year': year,
    })
    return build_daily_observations(raw, source_sha256='b' * 64)[0]


def assert_same_by_id(left, right, columns=None):
    a = left.set_index('observation_id').sort_index()
    b = right.set_index('observation_id').sort_index()
    pd.testing.assert_frame_equal(a if columns is None else a[columns],
                                  b if columns is None else b[columns])


@pytest.mark.parametrize('attribute,value', [('warehouse', 'Dilla'), ('year', 2018)])
def test_instrument_history_isolation_with_same_symbol(attribute, value):
    a = observations()
    b = observations(**{attribute: value})
    combined = engineer_features(pd.concat([a, b], ignore_index=True))
    changed = b.copy()
    changed['closing_price_birr'] *= 10
    changed['price_birr_per_kg'] *= 10
    mutated = engineer_features(pd.concat([a, changed], ignore_index=True))
    key = a.instrument_id.iloc[0]
    assert_same_by_id(combined[combined.instrument_id.eq(key)],
                      mutated[mutated.instrument_id.eq(key)], INSTRUMENT_FEATURES)
    assert combined.groupby('instrument_id').price_lag_1.first().eq(100).all()
    assert combined[combined.history_observations.eq(0)].price_lag_1.isna().all()


def test_sort_order_and_input_immutability():
    source = observations()
    original = source.copy(deep=True)
    assert_same_by_id(engineer_features(source),
                      engineer_features(source.sample(frac=1, random_state=11)))
    pd.testing.assert_frame_equal(source, original)


def test_exact_lags_rolling_returns_and_current_exclusion():
    source = observations(volumes=np.arange(1, 46))
    f = engineer_features(source)
    row = f.iloc[30]
    assert row.price_lag_1 == 129
    assert row.price_lag_20 == 110
    assert row.price_rolling_mean_30 == np.mean(np.arange(100, 130))
    assert row.price_rolling_std_30 == pytest.approx(np.std(np.arange(100, 130), ddof=1))
    assert row.price_rolling_min_7 == 123
    assert row.price_rolling_max_7 == 129
    assert row.return_1d == pytest.approx(129 / 128 - 1)
    assert row.return_5d == pytest.approx(129 / 124 - 1)
    assert row.vol_lag_1 == 30
    assert row.vol_rolling_mean_7 == 27
    assert f.price_rolling_std_7.iloc[:7].isna().all()
    assert f.price_rolling_std_7.iloc[7] > 0
    changed = source.copy()
    changed.loc[30, ['closing_price_birr', 'price_birr_per_kg']] *= 5
    new = engineer_features(changed)
    pd.testing.assert_series_equal(f.loc[30, INSTRUMENT_FEATURES], new.loc[30, INSTRUMENT_FEATURES])


def test_full_warmup_and_eligibility_boundary():
    f = engineer_features(observations())
    assert not f.feature_eligible.iloc[:30].any()
    assert f.feature_eligible.iloc[30:].all()
    assert f.price_rolling_mean_30.iloc[:30].isna().all()
    assert f.days_since_last_trade.isna().iloc[0]
    assert f.iloc[0]['missing__price_lag_20']
    assert not any(c.startswith('target_') for c in f)


def test_missing_price_never_fills_or_compresses_history():
    prices = np.arange(100, 180, dtype=float)
    prices[35] = np.nan
    f = engineer_features(observations(prices))
    assert len(f) == 80
    assert pd.isna(f.closing_price_birr.iloc[35])
    assert f.current_price_missing.iloc[35]
    assert f.price_lag_1.isna().iloc[36]
    assert f.return_1d.isna().iloc[36:38].all()
    assert f.price_rolling_mean_30.isna().iloc[36:66].all()
    assert not f.feature_eligible.iloc[35:66].any()
    assert f.feature_eligible.iloc[66]
    assert f.history_observations.iloc[36] == 36


@pytest.mark.parametrize('prices,expected', [([10.] * 40, 50),
    (list(range(1, 41)), 100), (list(range(40, 0, -1)), 0)])
def test_rsi_full_history_and_defined_degenerate_cases(prices, expected):
    rsi = compute_rsi(pd.Series(prices).shift(1))
    assert rsi.iloc[:15].isna().all()
    assert rsi.iloc[15:].eq(expected).all()


def test_market_known_price_denominator_and_cutoff():
    known = observations([100.], volumes=[2.])
    unknown = observations([np.nan], warehouse='Dilla', volumes=[8.])
    f = engineer_features(pd.concat([known, unknown], ignore_index=True))
    assert f.market_vwap.eq(100).all()
    assert f.market_total_vol.eq(10).all()
    assert f.market_priced_volume_ton.eq(2).all()
    assert f.market_unknown_price_volume_ton.eq(8).all()
    assert f.market_price_volume_coverage.eq(.2).all()
    assert f.market_active_instruments.eq(2).all()
    assert f.market_active_symbols.eq(1).all()
    with pytest.raises(ValueError, match='pre-close'):
        engineer_features(known, prediction_cutoff='pre_close')
    assert f.prediction_cutoff.eq(CUTOFF).all()


def test_all_unpriced_market_has_unknown_vwap_not_zero():
    f = engineer_features(observations([np.nan]))
    assert f.market_vwap.isna().all()
    assert f.market_price_volume_coverage.eq(0).all()
    assert not f.feature_eligible.any()


def test_partially_priced_cohort_is_conservatively_excluded_as_whole_cohort():
    # D03 cannot define the full cohort close from one known and one unknown
    # contributor. Its whole volume has an unknown COHORT price, even though
    # known_trade_value_birr separately preserves a partial source value.
    source = observations([100., np.nan], volumes=[2., 8.],
                           dates=[pd.Timestamp('2025-01-01')] * 2)
    assert source.known_trade_value_birr.iloc[0] > 0
    f = engineer_features(source)
    assert f.market_total_vol.iloc[0] == 10
    assert f.market_priced_volume_ton.iloc[0] == 0
    assert f.market_unknown_price_volume_ton.iloc[0] == 10
    assert pd.isna(f.market_vwap.iloc[0])


def test_market_rolling_includes_today_under_declared_cutoff():
    f = engineer_features(observations())
    assert f.market_vwap_ma7.iloc[:6].isna().all()
    assert f.market_vwap_ma7.iloc[6] == np.mean(np.arange(100, 107))
    assert f.market_vwap_ma30.iloc[29] == np.mean(np.arange(100, 130))


@pytest.mark.parametrize('last_index', [0, 6, 14, 29, 30, 39])
def test_complete_date_prefix_invariance(last_index):
    source = pd.concat([observations(), observations(warehouse='Dilla')], ignore_index=True)
    cutoff = sorted(source.trade_date.unique())[last_index]
    prefix = source[source.trade_date.le(cutoff)]
    full = engineer_features(source)
    assert_same_by_id(engineer_features(prefix), full[full.trade_date.le(cutoff)])


def test_future_mutation_and_append_do_not_change_available_features():
    source = observations()
    cutoff = source.trade_date.iloc[32]
    original = engineer_features(source)
    mutated = source.copy()
    after = mutated.trade_date.gt(cutoff)
    mutated.loc[after, 'closing_price_birr'] *= 50
    mutated.loc[after, 'price_birr_per_kg'] *= 50
    mutated.loc[after, 'volume_ton'] *= 20
    changed = engineer_features(mutated)
    appended = observations([20000., 1.], warehouse='Dilla',
                             dates=pd.date_range('2026-01-01', periods=2))
    extended = engineer_features(pd.concat([source, appended], ignore_index=True))
    before = original[original.trade_date.le(cutoff)]
    assert_same_by_id(before, changed[changed.trade_date.le(cutoff)])
    assert_same_by_id(before, extended[extended.trade_date.le(cutoff)])


def test_sparse_new_instrument_has_no_borrowed_warmup():
    a = observations()
    b = observations([999.], warehouse='Dilla', dates=[a.trade_date.iloc[-1]])
    f = engineer_features(pd.concat([a, b], ignore_index=True))
    new = f[f.instrument_id.eq(b.instrument_id.iloc[0])].iloc[0]
    assert new.history_observations == 0
    assert pd.isna(new.price_lag_20)
    assert not new.feature_eligible


def test_invalid_or_legacy_contract_is_rejected():
    source = observations()
    with pytest.raises(ValueError, match='Duplicate'):
        engineer_features(pd.concat([source, source.iloc[[0]]], ignore_index=True))
    with pytest.raises(ValueError, match='D03'):
        engineer_features(source.drop(columns='instrument_id'))
    source['target_price_t_plus_1'] = 100
    with pytest.raises(ValueError, match='D05'):
        engineer_features(source)
