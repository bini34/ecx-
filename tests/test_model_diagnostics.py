import json
import numpy as np
import pandas as pd
import pytest

from src.target_preparation import MODEL_INPUT_COLUMNS,CATEGORICAL_INPUTS,build_targets
from src.models.temporal_validation import make_temporal_folds
from src.models.evaluation import evaluate_predictions,persistence_predictions
from src.models.feature_diagnostics import (FEATURE_GROUPS,ablation_configurations,validate_columns,
    make_ablation_pipeline,select_ablation_inputs,ablation_fold_population,feature_inventory,
    training_feature_diagnostics,category_coverage,ablation_experiment_plan)
from src.models.model_diagnostics import (HORIZON_GROUPS,horizon_groups,distribution,
    diagnostic_report,fold_diagnostics,baseline_relative_metrics,training_majority_direction,
    majority_validation_score,fitted_feature_effects)


def data():
    n=60;dates=pd.date_range('2021-09-01',periods=n,freq='7D')
    d=pd.DataFrame({c:np.arange(n,dtype=float)+i+1 for i,c in enumerate(MODEL_INPUT_COLUMNS)})
    for c in CATEGORICAL_INPUTS:d[c]='known'
    d['symbol']='A';d['warehouse']='W';d['production_year']=2014
    d.loc[dates>=pd.Timestamp('2022-04-01'),'warehouse']='NEW'
    d['instrument_id']=[json.dumps(['A',w,2014],separators=(',',':')) for w in d.warehouse]
    d['observation_id']=[f'row-{i:03d}' for i in range(n)]
    d['trade_date']=dates;d['closing_price_birr']=100+np.arange(n,dtype=float)
    d['feature_eligible']=True
    return build_targets(d)


def fold():
    return make_temporal_folds(data(),windows=[('2022-01-01','2022-12-31')],
        min_train_rows=1,min_validation_rows=1,min_instruments=1)[0]


def audit():
    f=fold();v=f.validation
    return f,evaluate_predictions(v,persistence_predictions(v),training_instruments=set(f.train.instrument_id))[0]


def test_feature_partition_and_inventory_cover_only_allowlist():
    assert sorted(c for cols in FEATURE_GROUPS.values() for c in cols)==sorted(MODEL_INPUT_COLUMNS)
    inventory=feature_inventory(data())
    assert [r['feature'] for r in inventory]==list(MODEL_INPUT_COLUMNS)
    assert len(inventory)==51
    assert all(r['formula'] and r['availability'] and r['leakage_risk'] and r['predictive_purpose'] for r in inventory)
    assert 'nine observation' in next(r['formula'] for r in inventory if r['feature']=='momentum_10d')


def test_configurations_unique_stable_and_canonical():
    configs=ablation_configurations()
    assert configs==ablation_configurations() and len(configs)==7
    assert [c['feature_count'] for c in configs]==[51,1,44,36,41,39,47]
    assert len({tuple(c['features']) for c in configs})==7
    assert validate_columns(['month','closing_price_birr'])==('closing_price_birr','month')
    assert configs[1]['features']==['closing_price_birr']
    assert not set(CATEGORICAL_INPUTS)&set(configs[-1]['features'])


@pytest.mark.parametrize('bad',[[],['bad'],['target_price_t_plus_1'],['target_horizon_calendar_days'],
    ['target_observation_date'],['observation_id'],['closing_price_birr','closing_price_birr'],{'closing_price_birr'}])
def test_invalid_configurations_fail(bad):
    with pytest.raises(ValueError):validate_columns(bad)


def test_all_configurations_preserve_population_and_exclude_future_metadata():
    f=fold()
    for c in ablation_configurations():
        selected=ablation_fold_population(f,c['features'])
        assert selected['train_ids']==f.train.observation_id.tolist()
        assert selected['validation_ids']==f.validation.observation_id.tolist()
        changed=f.validation.copy();changed['target_price_t_plus_1']=9e9
        changed['target_horizon_calendar_days']=99999;changed['future_metadata']=1
        pd.testing.assert_frame_equal(selected['validation_inputs'],select_ablation_inputs(changed,columns=c['features']))
    assert MODEL_INPUT_COLUMNS==tuple(c['feature'] for c in feature_inventory(data()))


def test_dropped_feature_cannot_admit_new_invalid_observations():
    d=fold().validation.copy();d.loc[d.index[0],'price_lag_20']=np.nan
    with pytest.raises(ValueError,match='finite'):
        select_ablation_inputs(d,columns=['closing_price_birr'])


@pytest.mark.parametrize('configuration',ablation_configurations(),ids=lambda c:c['configuration_id'])
def test_small_synthetic_pipeline_fit_and_preprocessing_isolation(configuration):
    f=fold();cols=configuration['features']
    p=make_ablation_pipeline('ridge',cols)
    other=make_ablation_pipeline('ridge',cols)
    assert p.named_steps['model'] is not other.named_steps['model']
    p.fit(f.train,f.train.target_price_t_plus_1)
    processor=p.named_steps['preprocess']
    numeric=processor.named_transformers_.get('numeric')
    before=None if numeric is None else numeric.mean_.copy()
    val=f.validation.copy();val['volume_ton']*=1e8;val['origin']='unseen'
    assert np.isfinite(p.predict(val)).all()
    if before is not None:
        np.testing.assert_array_equal(before,numeric.mean_)
        assert numeric.n_samples_seen_==len(f.train)
    if 'categories' in processor.named_transformers_:
        assert 'NEW' not in processor.named_transformers_['categories'].categories_[-1]


def test_horizon_boundaries_unknown_and_long_horizons():
    x=pd.Series([1,2,3,4,7,8,30,31,90,91,591,np.nan])
    assert horizon_groups(x).tolist()==['1 day','2-3 days','2-3 days','4-7 days','4-7 days',
        '8-30 days','8-30 days','31-90 days','31-90 days','>90 days','>90 days','unavailable']


@pytest.mark.parametrize('bad',[0,-1,1.5,np.inf,-np.inf])
def test_invalid_horizons_rejected(bad):
    with pytest.raises(ValueError):horizon_groups(pd.Series([bad]))


def test_fold_membership_category_coverage_and_training_only_price_edges():
    f,a=audit();r=fold_diagnostics(f.train,a,fold_id='F01',cutoff=f.cutoff,endpoint=f.endpoint)
    assert a.seen_in_training.eq(False).any()
    assert r['n']==len(f.validation)
    assert r['training_price_edges']==np.unique(f.train.closing_price_birr.quantile([.25,.5,.75])).tolist()
    coverage=category_coverage(f.train,f.validation)
    assert any(x['level']=='NEW' and not x['seen_in_training'] and x['training_count']==0 for x in coverage)
    bad=a.copy();bad['seen_in_training']=True
    with pytest.raises(ValueError,match='corresponding fold'):fold_diagnostics(f.train,bad,fold_id='F01',cutoff=f.cutoff,endpoint=f.endpoint)


def test_training_quality_missingness_constants_nonfinite_and_sparse_levels():
    f=fold();d=f.train.copy();d['market_unknown_price_volume_ton']=0.
    d.loc[d.index[0],'price_lag_1']=np.nan;d.loc[d.index[1],'return_1d']=np.inf
    q=training_feature_diagnostics(d,f.cutoff)
    m={v['feature']:v for v in q['feature_summary']}
    assert m['price_lag_1']['missing']==1
    assert m['return_1d']['nonfinite_nonmissing']==1
    assert m['market_unknown_price_volume_ton']['constant']
    assert m['market_unknown_price_volume_ton']['near_constant']
    assert all(v['pearson_r'] is None for v in q['correlations'] if 'market_unknown_price_volume_ton' in [v['feature'],v['other']])
    assert all(v['training_count']==0 for v in category_coverage(d,f.validation) if v['level']=='NEW')
    json.dumps(q,allow_nan=False)


@pytest.mark.parametrize('function',['quality','inventory','majority','fold'])
def test_heldout_rows_cannot_influence_development_diagnostics(function):
    f,a=audit();bad=f.train.copy()
    bad.loc[bad.index[0],'feature_observation_date']=pd.Timestamp('2025-01-01')
    with pytest.raises(ValueError):
        if function=='quality':training_feature_diagnostics(bad,f.cutoff)
        if function=='inventory':feature_inventory(bad)
        if function=='majority':training_majority_direction(bad,f.cutoff)
        if function=='fold':fold_diagnostics(bad,a,fold_id='F01',cutoff=f.cutoff,endpoint=f.endpoint)


def test_training_label_endpoint_purge_is_required():
    f=fold();bad=f.train.copy();bad.loc[bad.index[0],'target_observation_date']=pd.Timestamp(f.cutoff)
    with pytest.raises(ValueError,match='purged'):training_majority_direction(bad,f.cutoff)


def test_majority_uses_training_labels_only_and_fixed_ties():
    f,a=audit();training=f.train.iloc[:3].copy()
    training['closing_price_birr']=10.;training['target_price_t_plus_1']=[11,9,10]
    ref=training_majority_direction(training,f.cutoff)
    assert ref['predicted_class']==-1 and ref['training_n']==3
    assert ref['training_class_counts']=={'-1':1,'0':1,'1':1}
    changed=a.copy();changed['target_price_t_plus_1']=changed.closing_price_birr+1000
    assert majority_validation_score(ref,changed)['accuracy_pct']==0
    assert training_majority_direction(training,f.cutoff)==ref
    with pytest.raises(ValueError):training_majority_direction(training.iloc[:0],f.cutoff)


def test_residuals_alignment_worst_errors_and_reproducibility():
    f,a=audit();p=persistence_predictions(f.validation)
    p['prediction']=f.validation.set_index('observation_id').loc[p.observation_id,'target_price_t_plus_1'].to_numpy()+2
    m,_=evaluate_predictions(f.validation,p.iloc[::-1],training_instruments=set(f.train.instrument_id))
    report=diagnostic_report(m,price_edges=[110,120])
    overall=report['groups'][0]
    assert overall['residual']['mean']==2 and overall['absolute_error']['mean']==2
    assert overall['metrics']['mae']==2
    other=diagnostic_report(m.sample(frac=1,random_state=42),price_edges=[110,120])
    assert json.dumps(report,allow_nan=False,sort_keys=True)==json.dumps(other,allow_nan=False,sort_keys=True)
    ids=[v['observation_id'] for v in report['worst_errors']]
    assert ids==sorted(ids)
    assert set(HORIZON_GROUPS)=={v['group'] for v in report['groups'] if v['dimension']=='horizon'}


def test_small_empty_groups_keep_undefined_scores_and_counts():
    _,a=audit();r=diagnostic_report(a.iloc[:1])
    singleton=r['groups'][0]
    assert singleton['small_subgroup'] and singleton['metrics']['r2'] is None
    empty=next(g for g in r['groups'] if g['group']=='>90 days')
    assert empty['observation_count']==0 and empty['metrics']['mae'] is None
    assert diagnostic_report(a.iloc[:0])['n']==0


@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf])
def test_nonfinite_report_values_rejected_without_population_shrinkage(bad):
    _,a=audit();a.loc[a.index[0],'prediction']=bad
    with pytest.raises(ValueError):diagnostic_report(a)
    with pytest.raises(ValueError):distribution([bad])


def test_baseline_relative_improvement_and_zero_baseline_policy():
    f,a=audit();perfect=a.copy();perfect['prediction']=perfect.target_price_t_plus_1
    r=baseline_relative_metrics(perfect,a.sample(frac=1,random_state=4))
    assert r['mae_improvement_pct']==100 and r['rmse_improvement_pct']==100
    assert baseline_relative_metrics(a,a)['rmse_improvement_pct']==0
    assert baseline_relative_metrics(perfect,perfect)['rmse_improvement_pct'] is None
    assert baseline_relative_metrics(a.iloc[:0],a.iloc[:0])['n']==0


@pytest.mark.parametrize('change',['drop','duplicate','actual','mask','instrument'])
def test_baseline_comparison_requires_identical_aligned_outcomes(change):
    _,a=audit();b=a.copy()
    if change=='drop':b=b.iloc[1:]
    if change=='duplicate':b.loc[b.index[1],'observation_id']=b.iloc[0].observation_id
    if change=='actual':b.loc[b.index[0],'target_price_t_plus_1']+=1
    if change=='mask':b.loc[b.index[0],'evaluated']=False
    if change=='instrument':b.loc[b.index[0],'instrument_id']='wrong'
    with pytest.raises(ValueError):baseline_relative_metrics(a,b)


def test_ridge_encoded_names_and_original_unit_coefficients_reconstruct_predictions():
    f=fold();p=make_ablation_pipeline('ridge',list(MODEL_INPUT_COLUMNS));p.fit(f.train,f.train.target_price_t_plus_1)
    report=fitted_feature_effects(p,'ridge')
    x=p.named_steps['inputs'].transform(f.validation)
    transformed=p.named_steps['preprocess'].transform(x)
    reconstructed=np.full(len(x),report['intercept_original_units'])
    for i,entry in enumerate(report['features']):
        name=entry['encoded_feature']
        value=x[name.removeprefix('numeric__')].to_numpy() if name.startswith('numeric__') else transformed[:,i]
        reconstructed+=value*entry['coefficient_original_unit']
    np.testing.assert_allclose(reconstructed,p.predict(f.validation),rtol=1e-11,atol=1e-10)
    assert 'causal' in report['limitation']


def test_tree_importance_is_only_from_a_small_fitted_synthetic_model():
    f=fold();p=make_ablation_pipeline('random_forest',['closing_price_birr','origin'],{'n_estimators':3,'max_depth':2})
    p.fit(f.train,f.train.target_price_t_plus_1)
    r=fitted_feature_effects(p,'random_forest')
    assert len(r['features'])==2 and sum(x['importance'] for x in r['features'])==pytest.approx(1)
    assert 'high-cardinality' in r['limitation'] and 'not causal' in r['limitation']


def test_unfitted_importance_cannot_be_fabricated():
    with pytest.raises((ValueError,AttributeError)):
        fitted_feature_effects(make_ablation_pipeline('ridge',['closing_price_birr']),'ridge')


def test_synthetic_heldout_transform_does_not_refit_or_read_future_labels():
    f=fold();p=make_ablation_pipeline('ridge',['closing_price_birr','origin'])
    p.fit(f.train,f.train.target_price_t_plus_1)
    means=p.named_steps['preprocess'].named_transformers_['numeric'].mean_.copy()
    held=f.validation.copy();held['feature_observation_date']=pd.Timestamp('2025-01-01')
    original=p.predict(held)
    held['target_price_t_plus_1']=1e12;held['target_horizon_calendar_days']=99999
    np.testing.assert_array_equal(original,p.predict(held))
    np.testing.assert_array_equal(means,p.named_steps['preprocess'].named_transformers_['numeric'].mean_)


def test_training_target_era_distributions_and_baseline_are_purged():
    f,a=audit();r=fold_diagnostics(f.train,a,fold_id='F01',cutoff=f.cutoff,endpoint=f.endpoint)
    assert r['training_persistence_metrics']['n']==len(f.train)
    assert set(r['training_target_distributions_by_year'])=={'2021'}
    assert r['training_target_distributions_by_year']['2021']['target_ratio']['n']==len(f.train)


def test_ablation_budget_is_bounded_unapproved_and_unexecuted():
    plan=ablation_experiment_plan()
    assert plan['maximum_additional_estimator_fits']==21
    assert plan['m02_budget_unchanged']==30 and plan['total_proposed_maximum_fits']==51
    assert plan['additional_final_refits']==0 and plan['expected_execution_seconds'] is None
    assert 'approval' in plan['status'] and 'M06' in plan['selection']
