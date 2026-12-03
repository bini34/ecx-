"""D05 label tests; feature prefix invariance is independently covered by D04."""
import json

import numpy as np
import pandas as pd
import pytest

from src.target_preparation import (MODEL_INPUT_COLUMNS, TARGET_COLUMNS,
    boundary_crossings, build_targets, select_model_inputs)


def observations(dates=('2024-12-30', '2025-01-03', '2025-02-10'),
                 prices=(100., 110., 99.), symbol='A', warehouse='W', year=2017):
    key = json.dumps([symbol, warehouse, year], separators=(',', ':'))
    return pd.DataFrame({
        'trade_date': dates, 'closing_price_birr': prices,
        'symbol': symbol, 'warehouse': warehouse, 'production_year': year,
        'instrument_id': key, 'observation_id': [key + ':' + d for d in dates],
        'feature_eligible': [True] * len(dates), 'lineage': list(range(len(dates)))})


@pytest.mark.parametrize('other', [{'symbol': 'B'}, {'warehouse': 'Other'}, {'year': 2018}])
def test_same_instrument_no_cross_targets(other):
    a = observations()
    b = observations(prices=(900., 800., 700.), **other)
    result = build_targets(pd.concat([b, a], ignore_index=True))
    own = result[result.instrument_id.eq(a.instrument_id.iloc[0])]
    assert own.target_price_t_plus_1.iloc[:2].tolist() == [110., 99.]
    assert own.target_price_t_plus_1.iloc[-1:].isna().all()
    paired = result.target_observation_id.notna()
    assert result.loc[paired, 'target_instrument_id'].eq(result.loc[paired, 'instrument_id']).all()


def test_irregular_dates_actual_horizon_and_boundary():
    d = build_targets(observations())
    assert d.target_horizon_calendar_days.iloc[:2].tolist() == [4, 38]
    assert d.target_observation_date.iloc[0] == pd.Timestamp('2025-01-03')
    assert d.feature_observation_date.equals(d.trade_date)
    assert boundary_crossings(d).tolist() == [True, False, False]
    assert boundary_crossings(d, '2025-01-03').tolist() == [True, False, False]
    assert not boundary_crossings(d, '2024-12-30').any()


def test_missing_immediate_next_price_not_skipped():
    d = build_targets(observations(prices=(100., np.nan, 120.)))
    assert d.target_observation_date.iloc[0] == pd.Timestamp('2025-01-03')
    assert d.target_observation_id.iloc[0] == d.observation_id.iloc[1]
    assert d.target_horizon_calendar_days.iloc[0] == 4
    assert pd.isna(d.target_price_t_plus_1.iloc[0])
    assert pd.isna(d.target_direction_t_plus_1.iloc[0])
    assert d.target_availability_status.iloc[0] == 'missing_next_price'
    assert d.target_price_t_plus_1.iloc[1] == 120
    assert d.target_price_available.iloc[1]
    assert not d.target_available.iloc[1]
    assert pd.isna(d.target_return_pct.iloc[1])
    assert d.target_availability_status.iloc[1] == 'missing_current_price'
    assert boundary_crossings(d).iloc[0]  # audit unpriced crossings too


def test_missing_both_prices():
    d = build_targets(observations(prices=(np.nan, np.nan, 120.)))
    assert d.target_availability_status.iloc[0] == 'missing_both_prices'
    assert not d.target_available.any()


def test_final_observation_and_singleton_have_no_fabricated_target():
    d = build_targets(observations(dates=('2024-12-30',), prices=(100.,)))
    for c in ('target_observation_date', 'target_observation_id', 'target_instrument_id',
              'target_horizon_calendar_days', 'target_price_t_plus_1',
              'target_price_change', 'target_return_pct', 'target_price_ratio',
              'target_direction_t_plus_1'):
        assert pd.isna(d[c].iloc[0])
    assert d.target_availability_status.iloc[0] == 'no_next_observation'
    assert not d.target_available.iloc[0]


@pytest.mark.parametrize('next_price,change,ratio,pct,direction', [
    (110., 10., 1.1, 10., 1), (90., -10., .9, -10., -1), (100., 0., 1., 0., 0)])
def test_movement_formulas(next_price, change, ratio, pct, direction):
    r = build_targets(observations(prices=(100., next_price, 100.))).iloc[0]
    assert r.target_price_change == change
    assert r.target_price_ratio == pytest.approx(ratio)
    assert r.target_return_pct == pytest.approx(pct)
    assert r.target_direction_t_plus_1 == direction
    assert r.target_available and r.feature_target_eligible
    assert r.target_exclusion_reason == ''


def test_preserves_all_rows_features_and_eligibility_and_input():
    source = observations()
    source.loc[0, 'feature_eligible'] = False
    before = source.copy(deep=True)
    result = build_targets(source.sample(frac=1, random_state=7))
    expected = before.assign(trade_date=pd.to_datetime(before.trade_date))
    pd.testing.assert_frame_equal(result[list(source)], expected)
    pd.testing.assert_frame_equal(source, before)
    assert len(result) == len(source)
    assert result.target_available.iloc[0] and not result.feature_target_eligible.iloc[0]
    assert not result.feature_target_eligible.iloc[-1]


def test_deterministic_order():
    source = pd.concat([observations(), observations(warehouse='X')], ignore_index=True)
    pd.testing.assert_frame_equal(build_targets(source),
                                 build_targets(source.sample(frac=1, random_state=11)))


def test_model_allowlist_excludes_all_target_and_evaluation_metadata():
    source = observations()
    for c in MODEL_INPUT_COLUMNS:
        if c not in source:
            source[c] = 1.
    d = build_targets(source)
    d['future_receipt_time'] = 'untrusted'
    d['realized_horizon'] = 999
    inputs = select_model_inputs(d)
    assert tuple(inputs) == MODEL_INPUT_COLUMNS
    assert not set(TARGET_COLUMNS) & set(inputs)
    assert not {'trade_date', 'observation_id', 'instrument_id', 'future_receipt_time',
                'realized_horizon', 'feature_eligible'} & set(inputs)
    assert len(inputs) == len(d)


def test_labels_can_change_when_future_appended_features_are_unchanged():
    source = observations()
    prefix = build_targets(source.iloc[:1])
    full = build_targets(source)
    assert pd.isna(prefix.target_price_t_plus_1.iloc[0])
    assert full.target_price_t_plus_1.iloc[0] == 110
    assert prefix.lineage.iloc[0] == full.lineage.iloc[0]


@pytest.mark.parametrize('bad', ['duplicate', 'missing_identity', 'wrong_instrument',
    'intraday', 'bad_price', 'string_eligibility', 'existing_target', 'empty'])
def test_reject_ambiguous_or_invalid_input(bad):
    d = observations()
    if bad == 'duplicate':
        d = pd.concat([d, d.iloc[:1]], ignore_index=True)
    elif bad == 'missing_identity':
        d.loc[0, 'warehouse'] = None
    elif bad == 'wrong_instrument':
        d.loc[0, 'production_year'] = 2018
    elif bad == 'intraday':
        d.loc[0, 'trade_date'] = '2024-12-30 12:00:00'
    elif bad == 'bad_price':
        d.loc[0, 'closing_price_birr'] = 0
    elif bad == 'string_eligibility':
        d['feature_eligible'] = 'False'
    elif bad == 'existing_target':
        d['target_price_t_plus_1'] = 1
    else:
        d = d.iloc[:0]
    with pytest.raises(ValueError):
        build_targets(d)
