"""Q01 cross-stage contracts; stage-level arithmetic/edge tests are reused."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import warnings

import numpy as np
import pandas as pd
import pytest

from src.data_preprocessing import build_daily_observations, preprocess_ecx_data
from src.feature_engineering import INSTRUMENT_FEATURES, engineer_features
from src.target_preparation import build_targets, select_model_inputs, MODEL_INPUT_COLUMNS
from src.models.temporal_split import temporal_split

ROOT = Path(__file__).resolve().parents[1]


def adversarial_raw():
    base = {'Commodity Name': 'Local Coffee', 'Description': 'Local Washed Sidama 2',
            'Symbol': 'LWSD2', 'Warehouse': 'Hawassa', 'Production Year': 2017,
            'Closing Price Birr per feresula': 3400., 'Trade Volume in Ton': 1.}
    rows = []
    dates = pd.date_range('2024-11-15', periods=60)
    for warehouse, year in [('Hawassa', 2017), ('Dilla', 2017), ('Hawassa', 2018)]:
        for i, date in enumerate(dates):
            row = {**base, 'Trade Date': date, 'Warehouse': warehouse, 'Production Year': year,
                   'Closing Price Birr per feresula': 3400. + 17 * i,
                   'Trade Volume in Ton': 1. + i / 100}
            if warehouse == 'Dilla' and i == 35:
                row['Closing Price Birr per feresula'] = np.nan
            rows.append(row)
            if warehouse == 'Hawassa' and year == 2017 and i == 5:
                rows.append(row.copy())  # ambiguous identical source contribution
    for date in pd.date_range('2025-01-01', periods=35):
        rows.append({**base, 'Trade Date': date, 'Production Year': 2019})
    for date in ['2025-03-01', '2026-09-01']:
        rows.append({**base, 'Trade Date': pd.Timestamp(date), 'Production Year': 2020})
    rows.append({**base, 'Trade Date': dates[0], 'Warehouse': None})
    return pd.DataFrame(rows)


def pipeline(raw, source_rows=None):
    daily, audit = build_daily_observations(raw, source_sha256='e' * 64, source_rows=source_rows)
    features = engineer_features(daily)
    targets = build_targets(features)
    split = temporal_split(targets)
    return daily, audit, features, targets, split


def aligned(d):
    return d.set_index('observation_id').sort_index()


def test_adversarial_pipeline_lineage_conservation_and_real_parser_conversion(tmp_path):
    raw = adversarial_raw()
    path = tmp_path / 'source.xlsx'
    raw.to_excel(path, index=False)
    original = path.read_bytes()
    daily = preprocess_ecx_data(path, tmp_path / 'daily.csv', audit_dir=tmp_path / 'audit')
    features = engineer_features(daily)
    targets = build_targets(features)
    split = temporal_split(targets)
    ledger = pd.read_csv(tmp_path / 'audit/source_rows.csv')
    represented = [s for ids in split.audit.source_record_ids for s in json.loads(ids)]
    accepted = ledger[ledger.status.ne('REJECTED')]
    assert len(represented) == len(set(represented)) == len(accepted)
    assert set(represented) == set(accepted.source_record_id)
    assert split.audit.source_count.sum() == len(raw) - 1
    assert len(daily) == 217  # 180 dense + 35 test-only + 2 sparse
    assert len(ledger) == len(raw) == 219
    assert ledger.status.eq('REJECTED').sum() == 1
    assert ledger.loc[ledger.status.eq('REJECTED'), 'reason'].str.len().gt(0).all()
    assert daily.volume_ton.sum() + 1 == pytest.approx(raw['Trade Volume in Ton'].sum())
    assert daily.source_count.gt(1).sum() == 1
    assert daily.processing_type.eq('Washed').all() and daily.origin.eq('Sidama').all()
    assert daily.grade.eq('2').all()
    np.testing.assert_allclose(daily.price_birr_per_kg, daily.closing_price_birr / 17, equal_nan=True)
    assert path.read_bytes() == original
    assert len(features) == len(targets) == len(split.audit) == len(daily)
    assert features.current_price_missing.sum() == 1
    assert set(features.instrument_id) == set(daily.instrument_id) == set(targets.instrument_id)
    assert features.trade_date.is_monotonic_increasing
    excluded = split.audit[split.audit.split_partition.eq('excluded')]
    assert excluded.split_exclusion_reasons.str.len().gt(0).all()


@pytest.mark.parametrize('cutoff', ['2024-11-15', '2024-12-19', '2024-12-31'])
def test_raw_future_mutation_removal_append_and_reordering_preserve_feature_prefix(cutoff):
    raw = adversarial_raw()
    rows = np.arange(2, len(raw) + 2)
    full = pipeline(raw)
    before = full[2].trade_date.le(cutoff)
    expected = aligned(full[2][before])
    mask = raw['Trade Date'].le(cutoff)
    # Removing future source rows is equivalent to a complete-date prefix.
    prefix = pipeline(raw[mask], source_rows=rows[mask])
    pd.testing.assert_frame_equal(expected, aligned(prefix[2]))
    poisoned = raw.copy()
    future = poisoned['Trade Date'].gt(cutoff)
    poisoned.loc[future, 'Closing Price Birr per feresula'] *= 10**8
    poisoned.loc[future, 'Trade Volume in Ton'] *= 10**5
    changed = pipeline(poisoned)[2]
    pd.testing.assert_frame_equal(expected, aligned(changed[changed.trade_date.le(cutoff)]))
    extra = raw.iloc[[0]].copy()
    extra['Trade Date'] = pd.Timestamp('2027-01-01')
    extra['Closing Price Birr per feresula'] = 1e12
    extended = pipeline(pd.concat([raw, extra], ignore_index=True))[2]
    pd.testing.assert_frame_equal(expected, aligned(extended[extended.trade_date.le(cutoff)]))
    shuffled = raw.sample(frac=1, random_state=17)
    reordered = pipeline(shuffled, source_rows=rows[shuffled.index])
    for i in (0, 2, 3):
        pd.testing.assert_frame_equal(aligned(full[i]), aligned(reordered[i]))
    pd.testing.assert_frame_equal(full[4].audit, reordered[4].audit)
    # Targets may legitimately change when successor observations are removed.
    last_prefix = prefix[3].groupby('instrument_id').tail(1)
    assert last_prefix.target_observation_date.isna().all()


def test_raw_peer_mutation_changes_same_day_market_but_not_other_instrument_history():
    raw = adversarial_raw()
    baseline = pipeline(raw)[2]
    altered = raw.copy()
    altered.loc[altered.Warehouse.eq('Dilla'), 'Closing Price Birr per feresula'] *= 100
    changed = pipeline(altered)[2]
    own = baseline.warehouse.eq('Hawassa') & baseline.production_year.eq(2017)
    a, b = aligned(baseline[own]), aligned(changed[own])
    pd.testing.assert_frame_equal(a[INSTRUMENT_FEATURES], b[INSTRUMENT_FEATURES])
    assert a.market_vwap.ne(b.market_vwap).any()  # legitimate same-date after-close peers
    assert not a.iloc[0].feature_eligible and pd.isna(a.iloc[0].price_lag_20)


def test_end_to_end_targets_split_test_only_instruments_and_endpoint():
    _, _, features, labels, split = pipeline(adversarial_raw())
    for _, g in labels.groupby('instrument_id'):
        g = g.sort_values('trade_date')
        assert g.target_observation_id.iloc[:-1].tolist() == g.observation_id.iloc[1:].tolist()
        assert g.target_observation_date.iloc[:-1].tolist() == g.trade_date.iloc[1:].tolist()
        assert pd.isna(g.target_direction_t_plus_1.iloc[-1])
    unknown = labels[labels.warehouse.eq('Dilla')].sort_values('trade_date')
    assert pd.isna(unknown.iloc[34].target_price_t_plus_1)
    assert unknown.iloc[34].target_observation_id == unknown.iloc[35].observation_id
    sparse = labels[labels.production_year.eq(2020)]
    assert sparse.iloc[0].target_horizon_calendar_days == 549
    assert not sparse.feature_eligible.any()
    assert split.train.target_observation_date.lt('2025-01-01').all()
    crossing = labels.feature_target_eligible & labels.trade_date.lt('2025-01-01') & labels.target_observation_date.ge('2025-01-01')
    assert crossing.sum() == 2
    assert set(labels.loc[crossing, 'observation_id']).isdisjoint(split.test.observation_id)
    assert set(split.train.observation_id).isdisjoint(split.test.observation_id)
    assert set(split.test.instrument_id) - set(split.train.instrument_id)
    limited = temporal_split(labels, evaluation_end='2025-01-05')
    assert limited.test.target_observation_date.le('2025-01-05').all()
    assert tuple(select_model_inputs(split.train)) == MODEL_INPUT_COLUMNS
    pd.testing.assert_series_equal(features.feature_eligible, labels.feature_eligible)


def test_original_backward_fill_is_rejected_by_prefix_oracle():
    # Execute the archived defective function in isolation, never its CLI.
    code = subprocess.check_output(['git', 'cat-file', 'blob',
        'b76028c932c517df50d1ea8d1aa89f6e4f1e6345:src/feature_engineering.py'], cwd=ROOT)
    namespace = {'__name__': 'q01_legacy_counterexample'}
    exec(compile(code.decode('utf-8-sig'), '<original_feature_engineering>', 'exec'), namespace)
    daily = pipeline(adversarial_raw())[0]
    single = daily[daily.warehouse.eq('Hawassa') & daily.production_year.eq(2017)]
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        old_full = namespace['engineer_features'](single.copy())
        old_prefix = namespace['engineer_features'](single.head(7).copy())
    assert old_full.price_lag_20.iloc[0] != old_prefix.price_lag_20.iloc[0]
    with pytest.raises(AssertionError):
        pd.testing.assert_series_equal(old_full.price_lag_20.head(7).reset_index(drop=True),
                                       old_prefix.price_lag_20.reset_index(drop=True))
    assert engineer_features(single).price_lag_20.iloc[:7].isna().all()
    assert engineer_features(single.head(7)).price_lag_20.isna().all()


@pytest.fixture(scope='module')
def real_pipeline(tmp_path_factory):
    folder = tmp_path_factory.mktemp('q01_real')
    source = ROOT / 'data/raw/ecx_coffee_data_2021_2026.xlsx'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    daily = preprocess_ecx_data(source, folder / 'daily.csv', audit_dir=folder / 'audit')
    features = engineer_features(daily)
    labels = build_targets(features)
    split = temporal_split(labels)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    return daily, features, labels, split, folder


def test_real_raw_to_split_reconciliation(real_pipeline):
    daily, features, labels, split, folder = real_pipeline
    summary = json.loads((folder / 'audit/summary.json').read_text())
    expected = (14571, 14565, 556, 8655, 13958, 8544, 6161, 2371)
    actual = (summary['input_rows'], len(daily), daily.instrument_id.nunique(),
              int(features.feature_eligible.sum()), int(labels.target_available.sum()),
              int(labels.feature_target_eligible.sum()), len(split.train), len(split.test))
    assert actual == expected
    ledger = pd.read_csv(folder / 'audit/source_rows.csv')
    ids = [s for group in split.audit.source_record_ids for s in json.loads(group)]
    assert len(ids) == len(set(ids)) == 14571
    assert set(ids) == set(ledger.source_record_id)
    assert summary['rejected_rows'] == 0
    assert daily.volume_ton.sum() == pytest.approx(298715.296)
    assert daily.known_trade_value_birr.sum() == pytest.approx(84604313527.)
    assert daily.closing_price_birr.isna().sum() == features.current_price_missing.sum() == 37
    pre = labels.feature_target_eligible & labels.trade_date.lt('2025-01-01')
    assert pre.sum() - len(split.train) == 12
    assert split.train.target_observation_date.ge('2025-01-01').sum() == 0
    assert len(set(split.test.instrument_id) - set(split.train.instrument_id)) == 19
    excluded = split.audit[split.audit.split_partition.eq('excluded')]
    assert excluded.split_exclusion_reasons.str.len().gt(0).all()


@pytest.mark.parametrize('cutoff', ['2022-12-31', '2024-12-31', '2025-12-31'])
def test_real_candidate_complete_date_feature_prefixes(real_pipeline, cutoff):
    daily, features, _, _, _ = real_pipeline
    prefix = engineer_features(daily[daily.trade_date.le(cutoff)])
    pd.testing.assert_frame_equal(aligned(prefix), aligned(features[features.trade_date.le(cutoff)]))
