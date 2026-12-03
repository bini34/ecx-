"""M03 metric references, identity alignment and fit-free baseline regressions."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.evaluation import (calculate_metrics, evaluate_predictions,
    movement_directions, persistence_predictions, price_metrics, summarize_evaluation)


def observations():
    return pd.DataFrame(dict(
        observation_id=['row-a','row-b','row-c'],instrument_id=['A','B','A'],
        trade_date=pd.to_datetime(['2023-01-01','2023-01-01','2023-01-02']),
        target_observation_date=pd.to_datetime(['2023-01-02','2023-01-02','2023-01-03']),
        closing_price_birr=[10.,100.,10.],target_price_t_plus_1=[11.,90.,10.],
        feature_target_eligible=[True,True,True],target_horizon_calendar_days=[1,1,1]))


def test_perfect_predictions():
    m=price_metrics([1,2,3],[1,2,3],[1,1,1])
    assert m['n']==3
    assert (m['mae'],m['rmse'],m['mape_pct'],m['r2'],m['directional_accuracy_pct'])==(0,0,0,1,100)


def test_known_independent_error_example():
    y,p=np.array([3,-.5,2,7]),np.array([2.5,0,2,8])
    m=price_metrics(y,p)
    assert m['mae']==.5
    assert m['rmse']==pytest.approx(np.sqrt(.375))
    assert m['r2']==pytest.approx(1-1.5/np.sum((y-y.mean())**2))
    assert m['mape_pct']==pytest.approx(100*(.5/3+1+0+1/7)/4)
    assert m['directional_accuracy_pct'] is None


def test_zero_mape_has_no_epsilon_or_changed_population():
    m=price_metrics([0,10],[1,10])
    assert m['n']==2 and m['mae']==.5
    assert m['mape_pct'] is None
    assert m['mape_zero_actual_count']==1 and m['mape_nonzero_actual_count']==1
    assert m['undefined_reasons']['mape_pct']=='zero_actual_denominator_in_population'


@pytest.mark.parametrize('predicted',[[5,5],[4,6]])
def test_constant_target_r2_is_explicitly_undefined(predicted):
    m=price_metrics([5,5],predicted)
    assert m['r2'] is None
    assert m['undefined_reasons']['r2']=='constant_actual_targets'


def test_singleton_and_empty_metrics():
    assert price_metrics([1],[2])['r2'] is None
    m=price_metrics([],[],[])
    assert m['n']==0 and m['mae'] is None and m['rmse'] is None and m['r2'] is None
    assert set(m['undefined_reasons'].values())=={'empty_evaluation'}


@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf])
@pytest.mark.parametrize('position',['actual','predicted','current'])
def test_nonfinite_vectors_rejected(bad,position):
    args=dict(actual=[1,2],predicted=[1,2],current=[1,1])
    args[position]=[1,bad]
    with pytest.raises(ValueError,match='finite one-dimensional'):
        price_metrics(**args)


def test_bad_shapes_lengths_and_overflow_rejected():
    for args in [([[1]], [1]),([1],[1,2]),([1],[1],[1,2]),([1e308],[-1e308])]:
        with pytest.raises(ValueError):
            price_metrics(*args)
    with pytest.raises(ValueError,match='overflow'):
        movement_directions([1e308],[-1e308])


def test_hardcoded_fifty_is_wrong_for_persistence():
    d=observations()
    audit,m=evaluate_predictions(d,persistence_predictions(d))
    # Up, down, unchanged actuals; persistence predicts unchanged for all three.
    assert m['directional_accuracy_pct']==pytest.approx(100/3)
    assert m['directional_accuracy_pct']!=50
    assert m['actual_direction_frequencies']=={
        k:{'count':1,'percent':pytest.approx(100/3)} for k in ['up','down','unchanged']}
    assert m['predicted_direction_frequencies']['unchanged']=={'count':3,'percent':100}
    assert m['binary_directional_n']==2 and m['binary_directional_accuracy_pct']==0
    assert m['always_up_directional_reference_pct']==pytest.approx(100/3)
    np.testing.assert_array_equal(audit.predicted_direction,[0,0,0])


def test_three_class_directions_and_all_flat_binary_undefined():
    assert movement_directions([11,9,10],[10,10,10]).tolist()==[1,-1,0]
    m=price_metrics([10,10],[10,10],[10,10])
    assert m['directional_accuracy_pct']==100 and m['binary_directional_n']==0
    assert m['binary_directional_accuracy_pct'] is None
    assert m['undefined_reasons']['binary_directional_accuracy_pct']=='no_nonflat_actual_movements'


def test_unchanged_predictions_remain_in_binary_denominator():
    m=price_metrics([11,9],[10,10],[10,10])
    assert m['binary_directional_n']==2 and m['binary_directional_accuracy_pct']==0


def test_missing_current_and_target_explicit_audit():
    d=observations()
    d.loc[0,'closing_price_birr']=np.nan
    d.loc[1,'target_price_t_plus_1']=np.nan
    d.loc[[0,1],'feature_target_eligible']=False
    p=persistence_predictions(d)
    assert pd.isna(p.loc[0,'prediction']) and p.loc[0,'prediction_status']=='missing_current_price'
    assert p.loc[1,'prediction']==100  # Known current, unknown outcome: no target filling.
    a,m=evaluate_predictions(d,p)
    assert m['n']==1 and m['excluded_observations']==2
    assert m['exclusion_counts_nonexclusive']['missing_closing_price_birr']==1
    assert m['exclusion_counts_nonexclusive']['missing_target_price_t_plus_1']==1
    assert a.evaluated.sum()==1


@pytest.mark.parametrize('value',[np.inf,-np.inf,0,-10,'bad'])
def test_invalid_current_never_gets_a_forecast(value):
    d=observations().astype({'closing_price_birr':object})
    d.loc[0,'closing_price_birr']=value
    p=persistence_predictions(d)
    assert pd.isna(p.loc[0,'prediction']) and p.loc[0,'prediction_status']=='invalid_current_price'


def test_successor_missing_price_is_not_skipped():
    from src.target_preparation import build_targets
    # Immediate unpriced successor remains unknown even with a later known price.
    d=pd.DataFrame(dict(observation_id=['first','unpriced','last'],
        instrument_id=['["A","W",2014]']*3,symbol=['A']*3,warehouse=['W']*3,
        production_year=[2014]*3,trade_date=pd.date_range('2023-01-01',periods=3),
        closing_price_birr=[10.,11.,12.],feature_eligible=[True]*3))
    d.loc[1,'closing_price_birr']=np.nan
    t=build_targets(d)
    first=t.loc[t.observation_id.eq(d.iloc[0].observation_id)].iloc[0]
    assert pd.isna(first.target_price_t_plus_1)
    assert first.target_observation_id==d.iloc[1].observation_id
    p=persistence_predictions(t)
    assert p.loc[p.observation_id.eq(first.observation_id),'prediction'].item()==first.closing_price_birr


def test_identity_alignment_is_deterministic_under_shuffling():
    d=observations()
    p=persistence_predictions(d)
    a,m=evaluate_predictions(d,p,training_instruments={'A'})
    b,n=evaluate_predictions(d.sample(frac=1,random_state=17),p.iloc[::-1],training_instruments={'A'})
    pd.testing.assert_frame_equal(a,b)
    assert m==n and m['seen_training_observations']==2 and m['unseen_training_observations']==1


@pytest.mark.parametrize('change',['drop','extra','duplicate','instrument','date'])
def test_alignment_errors_are_not_inner_joined_away(change):
    d=observations();p=persistence_predictions(d)
    if change=='drop': p=p.iloc[1:]
    if change=='extra': p.loc[3]=['extra','C',pd.Timestamp('2023-01-01'),1,True,'available']
    if change=='duplicate': p.loc[1,'observation_id']=p.loc[0,'observation_id']
    if change=='instrument': p.loc[0,'instrument_id']='WRONG'
    if change=='date': p.loc[0,'feature_observation_date']=pd.Timestamp('2022-12-31')
    with pytest.raises(ValueError): evaluate_predictions(d,p)


def test_missing_or_duplicate_observation_identity_rejected():
    for change in ['missing','duplicate','date','eligibility']:
        d=observations()
        if change=='missing':d.loc[0,'instrument_id']=None
        if change=='duplicate':d.loc[1,'observation_id']=d.loc[0,'observation_id']
        if change=='date':d.loc[0,'trade_date']=pd.NaT
        if change=='eligibility':d['feature_target_eligible']=1
        with pytest.raises(ValueError): evaluate_predictions(d,persistence_predictions(d))


def test_instrument_isolation_and_future_metadata_not_read():
    d=observations()
    p=persistence_predictions(d)
    assert p.prediction.tolist()==[10,100,10]
    changed=d.copy()
    changed['target_price_t_plus_1']=[9e9,8e9,7e9]
    changed['target_observation_date']=pd.Timestamp('2099-01-01')
    changed['future_leak']=123456789
    pd.testing.assert_frame_equal(p,persistence_predictions(changed))
    pd.testing.assert_frame_equal(p,persistence_predictions(d[['observation_id','instrument_id','trade_date','closing_price_birr']]))


@pytest.mark.parametrize('field',['prediction','target_price_t_plus_1','closing_price_birr'])
def test_nonfinite_eligible_values_raise_without_shrinking_population(field):
    d=observations();p=persistence_predictions(d)
    if field=='prediction':p.loc[0,field]=np.inf
    else:d.loc[0,field]=np.inf
    with pytest.raises(ValueError,match='refusing to change'):
        evaluate_predictions(d,p)


def test_negative_prediction_is_scored_not_silently_discarded():
    d=observations();p=persistence_predictions(d)
    p.loc[0,'prediction']=-100
    _,m=evaluate_predictions(d,p)
    assert m['n']==3 and m['max_absolute_error']==111


def test_empty_identity_aligned_evaluation():
    d=observations().iloc[:0]
    a,m=evaluate_predictions(d,persistence_predictions(d))
    assert a.empty and m['n']==0 and m['rmse'] is None and m['excluded_observations']==0


def test_pool_recomputes_errors_and_rejects_duplicate_ids():
    audits=[];scores=[]
    for prefix,actual in [('one',[10]),('three',[13,13,13])]:
        d=observations().iloc[:len(actual)].copy()
        d['observation_id']=[f'{prefix}-{i}' for i in range(len(d))]
        d['closing_price_birr']=10.;d['target_price_t_plus_1']=actual
        a,m=evaluate_predictions(d,persistence_predictions(d))
        audits.append(a);scores.append(m)
    pooled=summarize_evaluation(pd.concat(audits))
    assert pooled['n']==4 and pooled['mae']==2.25
    assert pooled['rmse']==pytest.approx(np.sqrt(27/4))
    assert pooled['rmse']!=np.mean([m['rmse'] for m in scores])
    with pytest.raises(ValueError,match='Repeated observation'):
        summarize_evaluation(pd.concat([audits[0],audits[0]]))


def test_compatibility_wrapper_and_no_forced_baseline_override():
    m=calculate_metrics(np.array([11,9,10]),np.array([10,10,10]),np.array([10,10,10]))
    assert m['Evaluated Observations']==3 and m['Directional Accuracy (%)']==pytest.approx(100/3)
    source=(Path(__file__).resolve().parents[1]/'src/models/train_models.py').read_text()
    assert "m_naive['Directional Accuracy (%)'] =" not in source
    assert 'from src.models.evaluation import calculate_metrics' in source


def test_persistence_requires_no_estimator_fitting(monkeypatch):
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import RandomForestRegressor
    from xgboost import XGBRegressor
    def forbidden(*args,**kwargs):raise AssertionError('No model fit permitted')
    for kind in [Ridge,RandomForestRegressor,XGBRegressor]:monkeypatch.setattr(kind,'fit',forbidden)
    d=observations()
    assert evaluate_predictions(d,persistence_predictions(d))[1]['n']==3
