"""Q02 temporal-to-serialized inference checks with independent references.

All fits use generated causal data. Production adapters must reject synthetic
artifacts; existing P02 dependency-mock wiring tests cover their positive branch.
"""
import copy
from dataclasses import replace
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
from unittest.mock import Mock

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.target_preparation import select_model_inputs, MODEL_INPUT_COLUMNS, CATEGORICAL_INPUTS
from src.models.evaluation import price_metrics, persistence_predictions, evaluate_predictions, summarize_evaluation
from src.models.inference import (InferenceService, FixedBlendService, request_from_observation,
    forecast_observation, prediction_series, FIXED_BLEND_ID, FIXED_BLEND_VERSION)
from src.models.model_diagnostics import baseline_relative_metrics, training_majority_direction, majority_validation_score
from src.models.prediction_availability import PredictionUnavailable
from src.models.temporal_validation import NUMERIC_INPUTS
import src.simulation.trading_engine as engine
from test_shared_inference import assert_unavailable

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('q02_fixture', ROOT / 'reports/validation/Q02/integration_fixture.py')
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
COMMIT = subprocess.check_output(['git', 'rev-parse', '9333a1d'], cwd=ROOT, text=True).strip()
# Same binary64 serialization tolerance as M05, in code-defined price units.
# Raw predictions have their own comparison: a price tolerance cannot hide a
# ratio error amplified by the current price. Decimal fixtures use 1e-12 below.
RTOL, ATOL = 1e-12, 1e-10


@pytest.fixture(scope='module')
def generated():
    frame = reference.make_frame()
    return frame, reference.folds(frame)


@pytest.fixture(scope='module')
def cases(generated):
    frame, folds = generated
    return {family: reference.make_case(frame, folds[1], family)
        for family in ['ridge', 'random_forest', 'xgboost']}


def probe(fold):
    # Includes the unseen eligible instrument and nonconsecutive source indices.
    return pd.concat([fold.validation.groupby('instrument_id').head(2), fold.validation.tail(1)]).drop_duplicates('observation_id')


@pytest.mark.parametrize('family', ['ridge', 'random_forest', 'xgboost'])
def test_independent_temporal_serialization_batch_point_and_frozen_preprocessing(tmp_path, cases, generated, monkeypatch, family):
    case = cases[family]
    frame = probe(generated[1][1])
    features = select_model_inputs(frame)
    pipeline = case['pipeline']
    before_state = reference.preprocessing_state(pipeline)
    raw_reference = reference.independent_raw(pipeline, family, features)
    np.testing.assert_allclose(pipeline.predict(features), raw_reference, rtol=RTOL, atol=ATOL)
    pre = pipeline.named_steps['preprocess']
    np.testing.assert_array_equal(pre.transform(pipeline.named_steps['inputs'].transform(features)), reference.manual_matrix(pipeline, features))
    service, store, trust = reference.publish(tmp_path / family, case, COMMIT)
    forbidden = Mock(side_effect=AssertionError('No refitting on reload/inference'))
    monkeypatch.setattr(StandardScaler, 'fit', forbidden)
    monkeypatch.setattr(OneHotEncoder, 'fit', forbidden)
    monkeypatch.setattr(type(pipeline), 'fit', forbidden)
    monkeypatch.setattr(type(pipeline.named_steps['model']), 'fit', forbidden)
    reloaded = store.load(trust.version, trust=trust, dataset=case['dataset'])
    assert reference.preprocessing_state(reloaded.pipeline) == before_state
    assert list(pre.feature_names_in_) == list(MODEL_INPUT_COLUMNS)
    loaded_raw, loaded_prices = reloaded.predict_outputs(features)
    current = features.closing_price_birr.to_numpy(dtype=float)
    expected_prices = raw_reference if family == 'ridge' else raw_reference * current
    np.testing.assert_allclose(loaded_raw, raw_reference, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(loaded_prices, expected_prices, rtol=RTOL, atol=ATOL)
    for position, (_, row) in enumerate(frame.iterrows()):
        point = service.predict(request_from_observation(row, family), features.iloc[[position]])
        assert point['status'] == 'available' and point['namespace'] == 'synthetic'
        expected = expected_prices[position]
        np.testing.assert_allclose(point['raw_model_output'], raw_reference[position], rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(point['pred_price'], expected, rtol=RTOL, atol=ATOL)
        change = expected - current[position]
        assert point['pred_change'] == pytest.approx(change, rel=RTOL, abs=ATOL)
        assert point['pred_return'] == pytest.approx(change / current[position], rel=RTOL, abs=1e-12)
        assert 100 * point['pred_return'] == pytest.approx(100 * change / current[position], rel=RTOL, abs=ATOL)
        assert point['pred_price_per_kg'] == pytest.approx(expected / 17, rel=RTOL, abs=ATOL)
        assert point['instrument_id'] == row.instrument_id and point['observation_id'] == row.observation_id
        assert point['model_version'] == trust.version
        assert point['dataset_version'] == case['dataset']['dataset_version']
        assert point['provenance']['manifest_sha256'] == trust.manifest_sha256
        assert point['provenance']['dataset_id'] == case['dataset']['dataset_id']
    assert reference.preprocessing_state(pipeline) == reference.preprocessing_state(reloaded.pipeline) == before_state
    forbidden.assert_not_called()


@pytest.mark.parametrize('fold_index', range(3))
def test_fold_to_real_fitted_inference_is_causal_and_training_only(tmp_path, generated, fold_index):
    frame, folds = generated
    fold = folds[fold_index]
    case = reference.make_case(frame, fold, 'ridge')
    train, valid = fold.train, fold.validation
    assert train.feature_observation_date.lt(fold.cutoff).all()
    assert train.target_observation_date.lt(fold.cutoff).all()
    assert valid.target_observation_date.le(fold.endpoint).all()
    assert not set(train.observation_id) & set(valid.observation_id)
    numeric = case['pipeline'].named_steps['preprocess'].named_transformers_['numeric']
    np.testing.assert_allclose(numeric.mean_, train[list(NUMERIC_INPUTS)].to_numpy(dtype=float).mean(axis=0), rtol=1e-14, atol=1e-12)
    assert numeric.n_samples_seen_ == len(train)
    encoder = case['pipeline'].named_steps['preprocess'].named_transformers_['categories']
    assert [a.tolist() for a in encoder.categories_] == [sorted(train[c].unique()) for c in CATEGORICAL_INPUTS]
    service, _, _ = reference.publish(tmp_path / fold.fold_id, case, COMMIT)
    row = probe(fold).iloc[0]
    features = select_model_inputs(pd.DataFrame([row]))
    expected = case['pipeline'].predict(features)[0]
    result = service.predict(request_from_observation(row, 'ridge'), features)
    assert result['status'] == 'available' and result['raw_model_output'] == expected
    state = reference.preprocessing_state(case['pipeline'])
    poisoned = valid.copy()
    poisoned['target_price_t_plus_1'] = 1e50
    poisoned['target_observation_date'] = pd.Timestamp('2099-01-01')
    poisoned['target_horizon_calendar_days'] = 999999
    np.testing.assert_array_equal(case['pipeline'].predict(valid), case['pipeline'].predict(poisoned))
    assert reference.preprocessing_state(case['pipeline']) == state
    unknown = valid[~valid.instrument_id.isin(train.instrument_id)]
    if len(unknown):
        row = unknown.iloc[0]
        result = service.predict(request_from_observation(row, 'ridge'), select_model_inputs(unknown.iloc[[0]]))
        assert result['status'] == 'available' and result['instrument_id'] == row.instrument_id
        assert row.warehouse not in encoder.categories_[list(CATEGORICAL_INPUTS).index('warehouse')]


def test_independent_metrics_exclusions_majority_and_baseline_relative_improvement():
    frame = reference.metric_frame()
    persistence = persistence_predictions(frame)
    model = persistence.copy()
    model.loc[:5, 'prediction'] = [105., 95., 102., 120., 90., 100.]
    baseline_audit, baseline = evaluate_predictions(frame, persistence)
    audit, metrics = evaluate_predictions(frame, model.iloc[::-1])
    assert metrics['n'] == 6 and metrics['input_observations'] == 9 and metrics['excluded_observations'] == 3
    assert metrics['directional_n'] == 6 and metrics['binary_directional_n'] == 4
    assert metrics['exclusion_counts_nonexclusive']['outside_approved_evaluation_population'] == 3
    assert metrics['exclusion_counts_nonexclusive']['missing_closing_price_birr'] == 1
    assert metrics['exclusion_counts_nonexclusive']['missing_target_price_t_plus_1'] == 1
    for supplied, predicted in [(metrics, model.prediction[:6]), (baseline, [100.] * 6)]:
        independent = reference.scalar_metrics(frame.target_price_t_plus_1[:6], predicted, [100.] * 6)
        for name, expected in independent.items():
            assert supplied[name] == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert metrics['directional_accuracy_pct'] == pytest.approx(500 / 6)
    assert baseline['directional_accuracy_pct'] == pytest.approx(100 / 3) != 50
    relative = baseline_relative_metrics(audit, baseline_audit.iloc[::-1])
    for key in ['mae', 'rmse', 'mape_pct']:
        assert relative[key + '_improvement_pct'] == pytest.approx(100 * (baseline[key] - metrics[key]) / baseline[key])
    training = frame.iloc[:6].copy()
    training['feature_observation_date'] = pd.to_datetime(training.trade_date)
    majority = training_majority_direction(training, '2024-01-01')
    assert majority['training_class_counts'] == {'-1': 2, '0': 2, '1': 2} and majority['predicted_class'] == -1
    assert majority_validation_score(majority, audit)['accuracy_pct'] == pytest.approx(100 / 3)
    # Unequal fold sizes/errors: all metrics must come from the pooled rows.
    first, second = audit.iloc[:2], audit.iloc[2:]
    pooled = summarize_evaluation(pd.concat([second, first]))
    assert pooled == metrics
    assert pooled['rmse'] != np.mean([summarize_evaluation(a)['rmse'] for a in [first, second]])


@pytest.mark.parametrize('actual,predicted,current', [
    ([10., 20., 30.], [10., 20., 30.], [10., 20., 30.]),
    ([10., 10.], [9., 11.], [9., 11.]),
    ([0., 10.], [1., 10.], [1., 10.]),
    ([], [], []), ([110., 90., 100.], [100., 100., 100.], [100.] * 3)])
def test_independent_metric_boundary_references(actual, predicted, current):
    expected = reference.scalar_metrics(actual, predicted, current)
    result = price_metrics(actual, predicted, current)
    for name, value in expected.items():
        if value is None:
            assert result[name] is None
        else:
            assert result[name] == pytest.approx(value, rel=1e-12, abs=1e-12)


def test_all_required_components_blend_independent_batch_reference_and_no_activation(tmp_path, cases, generated):
    frame = probe(generated[1][1])
    features = select_model_inputs(frame)
    services = {family: reference.publish(tmp_path / family, case, COMMIT)[0] for family, case in cases.items()}
    prices = {family: reference.independent_raw(case['pipeline'], family, features) for family, case in cases.items()}
    expected = .5 * prices['ridge'] + .25 * features.closing_price_birr.to_numpy() * prices['random_forest'] + .25 * features.closing_price_birr.to_numpy() * prices['xgboost']
    blend = FixedBlendService(FIXED_BLEND_ID, FIXED_BLEND_VERSION, services)
    for position, (_, row) in enumerate(frame.iterrows()):
        result = blend.predict(request_from_observation(row, FIXED_BLEND_ID), features.iloc[[position]])
        assert result['status'] == 'available' and result['namespace'] == 'synthetic'
        assert result['pred_price'] == pytest.approx(expected[position], rel=RTOL, abs=ATOL)
        assert result['pred_return'] == pytest.approx((expected[position] - row.closing_price_birr) / row.closing_price_birr, abs=1e-12)
        assert result['provenance']['weights'] == {'ridge': .5, 'random_forest': .25, 'xgboost': .25}
    assert not list(tmp_path.rglob('active.json'))


def test_actual_trusted_synthetic_fitted_model_cannot_enter_production_consumers(tmp_path, cases, generated):
    service, _, _ = reference.publish(tmp_path, cases['ridge'], COMMIT)
    validation = generated[1][1].validation
    frame = validation[validation.instrument_id.eq(validation.instrument_id.iloc[0])].head(10).reset_index(drop=True)
    positive = service.predict(request_from_observation(frame.iloc[0], 'ridge'), select_model_inputs(frame.iloc[[0]]))
    assert positive['status'] == 'available'  # Actual fitted inference, never a fallback-only test.
    assert_unavailable(forecast_observation(frame.iloc[[0]], 'ridge', service))
    with pytest.raises(PredictionUnavailable): prediction_series(frame, 'ridge', service)
    for caller in [engine.get_ml_predictions_for_symbol,
                   __import__('scripts.fee_hurdle_experiment', fromlist=['run_hurdle_sweep']).run_hurdle_sweep,
                   __import__('scripts.lubpaa4_per_trade_analysis', fromlist=['run_per_trade_analysis']).run_per_trade_analysis]:
        options = {} if caller == engine.get_ml_predictions_for_symbol else {'symbol': frame.symbol.iloc[0], 'start_date': ''}
        with pytest.raises(PredictionUnavailable): caller(frame, inference_service=service, **options)
    assert_unavailable(engine.compute_ridge_signal_up_to_t(frame, 0, inference_service=service))
    backtest = engine.backtest_strategies(frame, frame.symbol.iloc[0], start_date='', feature_path=None, inference_service=service)
    assert backtest['status'] == 'unavailable' and backtest['code']=='incompatible_source' and backtest['ml_trades'] is None
    assert all('ML' not in name for name in backtest['stats'])


def test_locally_trusted_payload_with_unfitted_preprocessing_fails_after_verified_deserialization(tmp_path, cases, generated, monkeypatch):
    service, store, trust = reference.publish(tmp_path, cases['ridge'], COMMIT)
    broken = copy.deepcopy(cases['ridge']['pipeline'])
    pre = broken.named_steps['preprocess']
    pre.transformers_[0] = ('numeric', StandardScaler(), list(NUMERIC_INPUTS))
    stream = io.BytesIO()
    joblib.dump(broken, stream, compress=3, protocol=5)
    payload = stream.getvalue()
    folder = store.versions / trust.version
    (folder / 'pipeline.joblib').write_bytes(payload)
    manifest = json.loads((folder / 'manifest.json').read_text())
    manifest['payload'].update(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    data = (json.dumps(manifest, sort_keys=True, indent=2) + '\n').encode()
    (folder / 'manifest.json').write_bytes(data)
    # Independent approval is confined to these known, locally generated test
    # bytes. This is not trust derived from an unknown package's checksum.
    reviewed = replace(trust, manifest_sha256=hashlib.sha256(data).hexdigest())
    loader = Mock(wraps=joblib.load)
    monkeypatch.setattr(joblib, 'load', loader)
    failed = InferenceService.synthetic_validation('ridge', 'ridge', replace(service.reference, trust=reviewed),
        service.dataset_reference, dataset_contract=service.dataset, store=store)
    frame = probe(generated[1][1])
    assert_unavailable(failed.predict(request_from_observation(frame.iloc[0], 'ridge'), select_model_inputs(frame.iloc[[0]])))
    loader.assert_called_once()
