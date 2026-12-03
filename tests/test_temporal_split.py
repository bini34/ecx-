import importlib.util
import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest

from src.models.temporal_split import temporal_split
from src.target_preparation import MODEL_INPUT_COLUMNS, build_targets, select_model_inputs


def candidate():
    dates = pd.to_datetime(['2024-12-30', '2024-12-31', '2025-01-01', '2025-01-02', '2025-01-05'])
    d = pd.DataFrame({c: [1.] * 5 for c in MODEL_INPUT_COLUMNS})
    d['trade_date'] = dates
    d['symbol'], d['warehouse'], d['production_year'] = 'A', 'W', 2017
    d['instrument_id'] = json.dumps(['A', 'W', 2017], separators=(',', ':'))
    d['observation_id'] = ['obs' + str(i) for i in range(5)]
    d['closing_price_birr'] = 100.
    d['feature_eligible'] = True
    return build_targets(d)


def test_boundary_equal_dates_and_old_split_counterexample():
    d = candidate()
    old_train = d.feature_target_eligible & d.feature_observation_date.lt('2025-01-01')
    assert (old_train & d.target_observation_date.ge('2025-01-01')).sum() == 1
    split = temporal_split(d)
    assert split.train.observation_id.tolist() == ['obs0']
    assert split.test.observation_id.tolist() == ['obs2', 'obs3']
    assert 'training_target_at_or_after_cutoff' in split.audit.iloc[1].split_exclusion_reasons
    assert not set(split.train.observation_id) & set(split.test.observation_id)
    assert pd.to_datetime(split.train.target_observation_date).lt('2025-01-01').all()


@pytest.mark.parametrize('column,value,reason', [
    ('target_observation_date', pd.NaT, 'invalid_target_observation_date'),
    ('target_price_t_plus_1', np.nan, 'invalid_target_price_t_plus_1'),
    ('target_observation_date', pd.Timestamp('2024-12-30'), 'nonforward_target_date'),
    ('warehouse', 'wrong', 'invalid_instrument_identity'),
    ('production_year', np.nan, 'invalid_instrument_identity'),
    ('instrument_id', 'wrong', 'invalid_instrument_identity'),
    ('target_instrument_id', 'wrong', 'invalid_target_identity'),
    ('feature_eligible', False, 'feature_ineligible'),
    ('target_available', False, 'target_ineligible'),
    ('feature_target_eligible', False, 'joint_ineligible'),
    ('price_lag_20', np.nan, 'unavailable_model_input'),
    ('target_price_ratio', 5., 'target_ratio_mismatch'),
])
def test_exclude_invalid_rows_with_reasons(column, value, reason):
    d = candidate()
    d.loc[0, column] = value
    s = temporal_split(d)
    row = s.audit.set_index('observation_id').loc['obs0']
    assert row.split_partition == 'excluded'
    assert reason in row.split_exclusion_reasons
    assert len(s.audit) == len(d)


def test_endpoint_inclusive_and_targets_beyond_endpoint():
    s = temporal_split(candidate(), evaluation_end='2025-01-02')
    assert s.test.observation_id.tolist() == ['obs2']
    assert 'after_evaluation_endpoint' in s.audit.iloc[3].split_exclusion_reasons
    assert len(temporal_split(candidate()).test) == 2  # no maximum horizon


def test_alternative_cutoff_purges_target_strictly_beyond_boundary():
    s = temporal_split(candidate(), cutoff='2025-01-03')
    assert s.train.observation_id.tolist() == ['obs0', 'obs1', 'obs2']
    assert s.test.empty
    assert 'training_target_at_or_after_cutoff' in s.audit.iloc[3].split_exclusion_reasons


@pytest.mark.parametrize('kwargs', [{'cutoff': '2025-01-01 12:00'}, {'evaluation_end': '2024-12-31'}])
def test_invalid_boundaries_fail(kwargs):
    with pytest.raises(ValueError):
        temporal_split(candidate(), **kwargs)


def test_metadata_allowlist_and_determinism_input_unchanged():
    d = candidate()
    before = d.copy(deep=True)
    s = temporal_split(d)
    pd.testing.assert_frame_equal(s.audit, temporal_split(d.sample(frac=1, random_state=3)).audit)
    pd.testing.assert_frame_equal(d, before)
    x = select_model_inputs(s.train)
    assert tuple(x) == MODEL_INPUT_COLUMNS
    assert not any(c.startswith('target_') or c.startswith('split_') for c in x)


def test_legacy_and_duplicate_ids_fail():
    with pytest.raises(ValueError, match='incompatible legacy'):
        temporal_split(candidate().drop(columns='target_observation_date'))
    d = candidate()
    d.loc[1, 'observation_id'] = 'obs0'
    with pytest.raises(ValueError, match='Duplicate'):
        temporal_split(d)


def test_invalid_successor_identity_also_excludes_its_parent_label():
    d = candidate()
    d.loc[1, 'warehouse'] = 'inconsistent successor warehouse'
    s = temporal_split(d)
    assert s.train.empty
    assert 'invalid_target_identity' in s.audit.iloc[0].split_exclusion_reasons


@pytest.mark.parametrize('path,entry', [('src/models/train_models.py', 'train_and_benchmark'),
    ('scripts/raw_vs_ratio_target_comparison.py', 'main')])
def test_training_entries_route_through_shared_policy_before_fit(monkeypatch, path, entry):
    spec = importlib.util.spec_from_file_location('m01_entry', Path(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def reject(*args, **kwargs):
        raise ValueError('shared split reached before fitting')
    monkeypatch.setattr(module, 'load_temporal_split', reject)
    with pytest.raises(ValueError, match='shared split reached'):
        getattr(module, entry)()


def test_legacy_bootstrap_stops_before_loading_weights(monkeypatch):
    import joblib
    import src.models.temporal_split as policy
    monkeypatch.setattr(policy, 'load_temporal_split', lambda: temporal_split(candidate()))
    def forbidden(*args, **kwargs):
        pytest.fail('Legacy model must not be loaded')
    monkeypatch.setattr(joblib, 'load', forbidden)
    with pytest.raises(RuntimeError, match='saved weights/encoder are legacy'):
        runpy.run_path('scripts/block_bootstrap_significance.py',run_name='__main__')
