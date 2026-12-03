import json
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.temporal_split import temporal_split
from src.models.temporal_validation import (DEFAULT_WINDOWS, NUMERIC_INPUTS, bounded_search_plan,
    load_validation_dataset, make_model_pipeline, make_temporal_folds, reconstructed_prices, select_configurations)
from src.target_preparation import MODEL_INPUT_COLUMNS, build_targets


def data():
    dates = pd.date_range('2021-01-01', '2025-02-01', freq='7D')
    n = len(dates)
    d = pd.DataFrame({c: np.arange(n, dtype=float)+i+1 for i,c in enumerate(MODEL_INPUT_COLUMNS)})
    d['symbol'], d['warehouse'], d['production_year'] = 'A', 'W', 2017
    d['processing_type'], d['origin'], d['grade'] = 'Washed', 'Sidama', '2'
    d['instrument_id'] = json.dumps(['A','W',2017],separators=(',',':'))
    d['trade_date'] = dates
    d['observation_id'] = ['obs'+str(i) for i in range(n)]
    d['feature_eligible'] = True
    return build_targets(d)


def folds(d=None, **kwargs):
    return make_temporal_folds(data() if d is None else d,
        min_train_rows=2,min_validation_rows=2,min_instruments=1,**kwargs)


def test_chronological_expansion_purging_endpoints_and_holdout_isolation():
    d = data()
    result = folds(d)
    prior = set()
    for fold in result:
        a, b = fold.train, fold.validation
        assert prior.issubset(a.observation_id)
        prior = set(a.observation_id)
        assert a.feature_observation_date.lt(fold.cutoff).all()
        assert a.target_observation_date.lt(fold.cutoff).all()
        assert b.feature_observation_date.ge(fold.cutoff).all()
        assert b.target_observation_date.le(fold.endpoint).all()
        assert a.target_observation_date.gt(a.feature_observation_date).all()
        assert b.target_observation_date.gt(b.feature_observation_date).all()
        assert not set(a.observation_id) & set(b.observation_id)
        held = fold.audit.feature_observation_date.ge('2025-01-01')
        assert fold.audit.loc[held, 'fold_partition'].eq('excluded').all()
        assert fold.audit.loc[held, 'fold_exclusion_reasons'].str.contains('heldout_period').all()
        crossing = d.feature_target_eligible & d.trade_date.lt(fold.cutoff) & d.target_observation_date.ge(fold.cutoff)
        assert crossing.sum() > 0
        assert not set(d.loc[crossing,'observation_id']) & set(b.observation_id)
        late = d.trade_date.between(fold.cutoff, fold.endpoint) & d.target_observation_date.gt(fold.endpoint)
        assert late.any()
        assert not set(d.loc[late,'observation_id']) & set(b.observation_id)
        excluded = fold.audit.fold_partition.eq('excluded')
        assert fold.audit.loc[excluded, 'fold_exclusion_reasons'].str.len().gt(0).all()
    assert len(result[0].train) < len(result[1].train) < len(result[2].train)


def test_reproducible_membership_after_row_reorder():
    d = data()
    for a,b in zip(folds(d),folds(d.sample(frac=1,random_state=42))):
        pd.testing.assert_frame_equal(a.audit,b.audit)


def test_validation_target_exactly_at_endpoint_is_retained():
    result = folds(windows=(('2022-01-01','2022-12-30'),))[0]
    assert result.validation.target_observation_date.eq('2022-12-30').sum() == 1
    late = result.audit.feature_observation_date.eq('2022-12-30')
    assert result.audit.loc[late,'fold_partition'].eq('excluded').all()
    assert result.audit.loc[late,'fold_exclusion_reasons'].str.contains('after_evaluation_endpoint').all()


@pytest.mark.parametrize('windows', [[], [('2025-01-01','2025-12-31')],
    [('2024-01-01','2025-01-01')], [('2023-01-01','2023-12-31'),('2023-12-01','2024-12-31')],
    [('2024-01-01 12:00','2024-12-31')]])
def test_invalid_or_holdout_windows_rejected(windows):
    with pytest.raises(ValueError):
        folds(windows=windows)


def test_insufficient_history_is_explicit_not_silently_skipped():
    d = data().iloc[:4]
    with pytest.raises(ValueError,match='Insufficient'):
        folds(d)
    assert all(f.coverage == 'insufficient' for f in folds(d,strict=False))
    with pytest.raises(ValueError,match='cutoff must not be moved'):
        folds(holdout='2026-01-01')


def test_train_scaler_encoder_stats_and_validation_transform_never_refit():
    fold = folds()[0]
    train, val = fold.train, fold.validation.copy()
    model = make_model_pipeline('ridge')
    model.fit(train, train.target_price_t_plus_1)  # small synthetic only
    scaler = model.named_steps['preprocess'].named_transformers_['numeric']
    encoder = model.named_steps['preprocess'].named_transformers_['categories']
    np.testing.assert_allclose(scaler.mean_, train[list(NUMERIC_INPUTS)].mean().to_numpy())
    assert scaler.n_samples_seen_ == len(train)
    old_mean, old_var = scaler.mean_.copy(), scaler.var_.copy()
    old_categories = [v.copy() for v in encoder.categories_]
    val['volume_ton'] *= 1e12
    val['origin'] = 'validation_only'
    def forbidden(*args, **kwargs):
        pytest.fail('Validation transformation refitted learned preprocessing')
    scaler.fit = forbidden
    encoder.fit = forbidden
    assert np.isfinite(model.predict(val)).all()
    np.testing.assert_array_equal(old_mean,scaler.mean_)
    np.testing.assert_array_equal(old_var,scaler.var_)
    for old,new in zip(old_categories,encoder.categories_):
        np.testing.assert_array_equal(old,new)
    assert 'validation_only' not in encoder.categories_[1]


def test_future_mutation_does_not_affect_fitted_train_transformations():
    d = data()
    mutated = d.copy()
    mutated.loc[mutated.trade_date.ge('2022-01-01'),'volume_ton'] *= 1e15
    a,b = folds(d)[0], folds(mutated)[0]
    first, second = make_model_pipeline('ridge'), make_model_pipeline('ridge')
    first.fit(a.train,a.train.target_price_t_plus_1)
    second.fit(b.train,b.train.target_price_t_plus_1)
    for name in ['mean_','var_','scale_']:
        np.testing.assert_array_equal(getattr(first.named_steps['preprocess'].named_transformers_['numeric'],name),
                                      getattr(second.named_steps['preprocess'].named_transformers_['numeric'],name))


def test_final_training_scaler_is_frozen_for_synthetic_heldout():
    split = temporal_split(data())
    model = make_model_pipeline('ridge')
    model.fit(split.train,split.train.target_price_t_plus_1)
    scaler = model.named_steps['preprocess'].named_transformers_['numeric']
    mean = scaler.mean_.copy()
    heldout = split.test.copy(); heldout['volume_ton'] = 1e30
    assert np.isfinite(model.predict(heldout)).all()
    np.testing.assert_array_equal(scaler.mean_,mean)
    assert scaler.n_samples_seen_ == len(split.train)


@pytest.mark.parametrize('kind',['random_forest','xgboost'])
def test_tree_pipelines_are_unscaled_seeded_and_lightweight_synthetic_only(kind):
    fold = folds()[0]
    model = make_model_pipeline(kind,{'n_estimators':2,'max_depth':1})
    assert model.named_steps['preprocess'].transformers[0][1] == 'passthrough'
    assert model.named_steps['model'].get_params()['n_jobs'] == 1
    assert model.named_steps['model'].get_params()['random_state'] == 42
    model.fit(fold.train,fold.train.target_price_ratio)
    prices = reconstructed_prices(kind,model.predict(fold.validation),fold.validation.closing_price_birr)
    assert np.isfinite(prices).all()


def test_allowlist_drops_target_date_horizon_and_split_metadata():
    fold = folds()[0]
    p = make_model_pipeline('ridge')
    p.fit(fold.train,fold.train.target_price_t_plus_1)
    transformed = p.named_steps['inputs'].transform(fold.train)
    assert tuple(transformed) == MODEL_INPUT_COLUMNS
    assert not any(c.startswith(('target_','fold_','split_')) for c in transformed)
    assert len(p.named_steps['preprocess'].feature_names_in_) == 51
    with pytest.raises((KeyError,ValueError)):
        p.predict(fold.validation.drop(columns='price_lag_20'))
    bad = fold.validation.copy(); bad['price_lag_20'] = np.nan
    with pytest.raises(ValueError,match='finite'):
        p.predict(bad)


def test_tree_preprocessing_keeps_mixed_boolean_numeric_values_without_scaling():
    d = data()
    d['is_byproduct'] = np.arange(len(d)) % 2 == 0
    d['is_harvest_season'] = True
    train = folds(d)[0].train
    pipeline = make_model_pipeline('random_forest',{'n_estimators':2})
    selected = pipeline.named_steps['inputs'].fit_transform(train)
    transformed = pipeline.named_steps['preprocess'].fit_transform(selected)
    assert transformed.dtype.kind == 'f'
    np.testing.assert_array_equal(transformed[:,:len(NUMERIC_INPUTS)],train[list(NUMERIC_INPUTS)].to_numpy(dtype=float))
    assert not hasattr(pipeline.named_steps['model'],'estimators_')


def test_unseen_instrument_is_not_pooled_or_dropped():
    d = data()
    new = d[d.trade_date.ge('2023-01-01')].copy()
    new['warehouse'] = 'New'
    new['instrument_id'] = json.dumps(['A','New',2017],separators=(',',':'))
    new['observation_id'] += '_new'
    # Reconstruct labels using exactly D05 policy for the new instrument.
    from src.target_preparation import TARGET_COLUMNS
    new = build_targets(new.drop(columns=list(TARGET_COLUMNS)))
    result = folds(pd.concat([d,new],ignore_index=True))[1]
    unseen = set(result.validation.instrument_id)-set(result.train.instrument_id)
    assert unseen == {new.instrument_id.iloc[0]}


def score_fixture():
    return [dict(candidate_id=c['candidate_id'],fold_id=f'F{i:02d}',partition='validation',
        validation_endpoint=DEFAULT_WINDOWS[i-1][1], rmse_price=1.)
        for c in bounded_search_plan()['candidates'] for i in range(1,4)]


def test_bounded_selection_synthetic_ties_are_ordered_and_never_use_holdout():
    plan = bounded_search_plan()
    assert len(plan['candidates']) == 9 and plan['maximum_total_model_fits'] == 30
    selected = select_configurations(score_fixture())
    assert [selected[k]['candidate_id'] for k in ['ridge','random_forest','xgboost']] == ['C01','C04','C06']
    bad = score_fixture(); bad[0]['partition'] = 'heldout'
    with pytest.raises(ValueError,match='development'):
        select_configurations(bad)
    with pytest.raises(ValueError,match='Complete'):
        select_configurations(score_fixture()[:-1])


def test_loader_rejects_legacy_and_wrong_manifest(tmp_path):
    with pytest.raises(ValueError,match='D06'):
        load_validation_dataset(tmp_path/'legacy.csv')
    (tmp_path/'manifest.json').write_text('{}')
    with pytest.raises(ValueError,match='manifest hash'):
        load_validation_dataset(tmp_path)


@pytest.mark.parametrize('path,entry',[('src/models/train_models.py','train_and_benchmark'),
    ('scripts/raw_vs_ratio_target_comparison.py','main')])
def test_old_production_fit_entries_cannot_bypass_plan(monkeypatch,path,entry):
    spec = importlib.util.spec_from_file_location('m02_guarded_entry',Path(path))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    monkeypatch.setattr(module,'load_temporal_split',lambda *a: temporal_split(data()))
    with pytest.raises(RuntimeError,match='M02 prepares'):
        getattr(module,entry)()
