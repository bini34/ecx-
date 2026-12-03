import copy
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import subprocess
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.contracts import ArtifactReference,DatasetReference
from src.target_preparation import MODEL_INPUT_COLUMNS,select_model_inputs
from src.models.artifacts import (ArtifactStore,ArtifactNotFoundError,ArtifactIntegrityError,
    ArtifactTrustError,ArtifactCompatibilityError,LoadedArtifact,TrustApproval,ARTIFACT_SCHEMA_VERSION)
from src.models.inference import (InferenceService,FixedBlendService,forecast_observation,
    prediction_series,request_from_observation,FIXED_BLEND_ID,FIXED_BLEND_VERSION,FIXED_BLEND_WEIGHTS)
from src.models.prediction_availability import PredictionUnavailable
from src.models.price_reconstruction import reconstruct_prices,price_details,PRICE_UNITS,fixed_blend_prices
import src.simulation.trading_engine as engine

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('p02_fixture',ROOT/'reports/validation/P02/synthetic_fixture.py')
fixture_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture_module)
COMMIT=subprocess.check_output(['git','rev-parse','2d5e7d7'],cwd=ROOT,text=True).strip()


@pytest.fixture(scope='module')
def cases():return {family:fixture_module.make_case(family) for family in ['ridge','random_forest','xgboost']}


@pytest.fixture
def synthetic(tmp_path,cases):
    case,frame=cases['ridge']
    service,store,trust=fixture_module.publish_case(tmp_path/'synthetic artifacts','ridge',case,COMMIT)
    return service,store,trust,frame.copy()


def inputs(frame,model='ridge'):
    return request_from_observation(frame.iloc[0],model),select_model_inputs(frame.iloc[[0]])


def assert_unavailable(result):
    assert result['status']=='unavailable' and result['code'] and result['reason']
    assert all(result.get(k) is None for k in ['pred_price','pred_return','raw_model_output','pred_change',
        'pred_price_per_kg','confidence','prediction_interval','signal'])


@pytest.mark.parametrize('family',['ridge','random_forest','xgboost'])
def test_trusted_synthetic_reload_and_shared_price_parity(tmp_path,cases,family):
    case,frame=cases[family];service,store,trust=fixture_module.publish_case(tmp_path/family,family,case,COMMIT)
    request,features=inputs(frame,family);raw=case['pipeline'].predict(features)[0]
    expected=raw if family=='ridge' else raw*features.closing_price_birr.iloc[0]
    result=service.predict(request,features)
    assert result['status']=='available' and result['namespace']=='synthetic'
    assert result['raw_model_output']==raw and result['pred_price']==expected
    assert result['price_units']==PRICE_UNITS and result['pred_price_per_kg']==expected/17
    assert result['model_version']==trust.version and result['dataset_version']==case['dataset']['dataset_version']
    assert result['as_of']==pd.Timestamp(frame.trade_date.iloc[0]).date().isoformat()
    assert result['target_observation_date'] is None and result['confidence'] is None and result['signal'] is None
    assert result['provenance']['manifest_sha256']==trust.manifest_sha256
    json.dumps(result,allow_nan=False)


def test_exact_ordering_no_future_fields_and_no_refit(synthetic,monkeypatch):
    service,_,_,frame=synthetic;request,features=inputs(frame)
    pipeline=service.loaded.pipeline
    scaler=pipeline.named_steps['preprocess'].named_transformers_['numeric']
    encoder=pipeline.named_steps['preprocess'].named_transformers_['categories']
    old_mean=scaler.mean_.copy();old_categories=copy.deepcopy(encoder.categories_)
    predictor=Mock(wraps=pipeline.predict);monkeypatch.setattr(pipeline,'predict',predictor)
    monkeypatch.setattr(pipeline,'fit',Mock(side_effect=AssertionError('No inference refit')))
    monkeypatch.setattr(scaler,'fit',Mock(side_effect=AssertionError('No scaler refit')))
    monkeypatch.setattr(encoder,'fit',Mock(side_effect=AssertionError('No encoder refit')))
    monkeypatch.setattr(pipeline.named_steps['model'],'fit',Mock(side_effect=AssertionError('No estimator refit')))
    before=service.predict(request,features)
    after=service.predict(request,features.loc[:,list(reversed(features.columns))])
    assert before==after and before['status']=='available'
    assert list(predictor.call_args.args[0].columns)==list(MODEL_INPUT_COLUMNS)
    np.testing.assert_array_equal(scaler.mean_,old_mean)
    for a,b in zip(encoder.categories_,old_categories):np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize('change,code',[
    ('missing','missing_features'),('future_price','unexpected_features'),('successor_date','unexpected_features'),
    ('horizon','unexpected_features'),('extra','unexpected_features'),('duplicate','incompatible_feature_schema'),
    ('nan','invalid_model_input'),('inf','invalid_model_input'),('text_number','invalid_model_input'),
    ('category','invalid_model_input'),('zero_price','invalid_current_price')])
def test_strict_features_never_enter_estimator(synthetic,monkeypatch,change,code):
    service,_,_,frame=synthetic;request,features=inputs(frame)
    predictor=Mock(side_effect=AssertionError('Invalid inputs cannot reach fitted pipeline'))
    monkeypatch.setattr(service.loaded.pipeline,'predict',predictor)
    if change=='missing':features=features.drop(columns='volume_ton')
    if change=='future_price':features['target_price_t_plus_1']=9999
    if change=='successor_date':features['target_observation_date']='2099-01-01'
    if change=='horizon':features['forecast_horizon_days']=12
    if change=='extra':features['unapproved_feature']=1
    if change=='duplicate':features=pd.concat([features,features[['volume_ton']]],axis=1)
    if change=='nan':features['volume_ton']=np.nan
    if change=='inf':features['volume_ton']=np.inf
    if change=='text_number':features['volume_ton']='2'
    if change=='category':features['origin']=None
    if change=='zero_price':features['closing_price_birr']=0
    result=service.predict(request,features)
    assert_unavailable(result);assert result['code']==code;predictor.assert_not_called()


@pytest.mark.parametrize('change',['future','past','intraday','timezone','missing_date','bad_instrument',
    'wrong_warehouse','wrong_year','wrong_observation','history','eligibility','cutoff','unit','model','future_request'])
def test_instrument_asof_and_availability_gates(synthetic,change):
    service,_,_,frame=synthetic;request,features=inputs(frame)
    if change=='future':request['as_of']='2023-12-31'
    if change=='past':request['as_of']='2022-01-01'
    if change=='intraday':request['as_of']='2023-03-03T12:00:00'
    if change=='timezone':request['as_of']='2023-03-03T00:00:00Z'
    if change=='missing_date':request.pop('feature_observation_date')
    if change=='bad_instrument':request['instrument_id']='["OTHER","Synthetic warehouse",2017]'
    if change=='wrong_warehouse':features['warehouse']='OTHER'
    if change=='wrong_year':features['production_year']=2018
    if change=='wrong_observation':request['observation_id']='wrong'
    if change=='history':request['history_observations']=29
    if change=='eligibility':request['feature_eligible']=False
    if change=='cutoff':request['prediction_cutoff']='before_close'
    if change=='unit':request['price_units']='USD/ton'
    if change=='model':request['requested_model']='random_forest'
    if change=='future_request':request['target_price_t_plus_1']=99999
    assert_unavailable(service.predict(request,features))


def test_fitted_unknown_category_policy_is_preserved(synthetic):
    service,_,_,frame=synthetic;request,features=inputs(frame);features['origin']='UNSEEN_AT_FIT'
    assert service.loaded.pipeline.named_steps['preprocess'].named_transformers_['categories'].handle_unknown=='ignore'
    assert service.predict(request,features)['status']=='available'


def test_unsupported_fitted_category_is_explicit_failure(synthetic):
    service,_,_,frame=synthetic;request,features=inputs(frame);features['origin']='UNSEEN_AT_FIT'
    service.loaded.pipeline.named_steps['preprocess'].named_transformers_['categories'].handle_unknown='error'
    assert_unavailable(service.predict(request,features))


@pytest.mark.parametrize('raw',[np.nan,np.inf,-np.inf,0.,-1.])
def test_invalid_estimator_output_is_unavailable(synthetic,monkeypatch,raw):
    service,_,_,frame=synthetic;request,features=inputs(frame)
    monkeypatch.setattr(service.loaded.pipeline,'predict',lambda x:np.array([raw]))
    assert_unavailable(service.predict(request,features))


@pytest.mark.parametrize('target',['price_difference','decimal_return','percentage_return','unknown'])
def test_unsupported_target_representations_are_rejected(target,synthetic):
    with pytest.raises(ValueError):reconstruct_prices([.02],[5000.],target)
    service,_,_,frame=synthetic;request,features=inputs(frame)
    service.loaded.manifest['target_type']=target
    assert_unavailable(service.predict(request,features))


def test_reconstruction_conventions_and_nonfinite_arithmetic():
    np.testing.assert_array_equal(reconstruct_prices([5100.],[5000.],'direct_price'),[5100.])
    np.testing.assert_array_equal(reconstruct_prices([1.02],[5000.],'price_ratio'),[5100.])
    np.testing.assert_array_equal(reconstruct_prices([2.],[5000.],'price_ratio'),[10000.])
    change,returns,perkg=price_details([5100.],[5000.])
    assert change[0]==100 and returns[0]==.02 and perkg[0]==300
    for raw,current in [(1e308,1e308),(1e-300,1e-300)]:
        with pytest.raises((ValueError,FloatingPointError)):reconstruct_prices([raw],[current],'price_ratio')
    with pytest.raises((ValueError,FloatingPointError)):price_details([1e308],[1e-300])


def test_synthetic_isolation_and_no_namespace_promotion(synthetic):
    service,store,trust,frame=synthetic
    with pytest.raises(AttributeError):service.namespace='production'
    assert_unavailable(forecast_observation(frame.iloc[[0]],'ridge',service))
    with pytest.raises(PredictionUnavailable):prediction_series(frame,'ridge',service)
    with pytest.raises(PredictionUnavailable):engine.get_ml_predictions_for_symbol(frame,inference_service=service)
    assert engine.compute_ridge_signal_up_to_t(frame.reset_index(drop=True),0,inference_service=service)['signal'] is None
    wrong=InferenceService('ridge','ridge',service.reference,service.dataset_reference,dataset_contract=service.dataset,store=store)
    assert_unavailable(wrong.predict(*inputs(frame)))


def test_different_target_semantics_are_not_reinterpreted(synthetic):
    service,store,_,frame=synthetic
    different=dict(service.dataset,target_definition='Next business day market-wide average')
    failed=InferenceService.synthetic_validation('ridge','ridge',service.reference,service.dataset_reference,
        dataset_contract=different,store=store)
    assert_unavailable(failed.predict(*inputs(frame)))


@pytest.mark.parametrize('fault',['missing_manifest','missing_payload','corrupt_manifest','corrupt_payload','untrusted'])
def test_actual_M05_load_failure_precedes_deserialization(synthetic,monkeypatch,fault):
    import joblib
    service,store,trust,frame=synthetic
    load=Mock(side_effect=AssertionError('No bad artifact may deserialize'));monkeypatch.setattr(joblib,'load',load)
    reference=service.reference
    folder=store.versions/trust.version
    if fault=='missing_manifest':(folder/'manifest.json').unlink()
    if fault=='missing_payload':(folder/'pipeline.joblib').unlink()
    if fault=='corrupt_manifest':(folder/'manifest.json').write_bytes(b'{}')
    if fault=='corrupt_payload':(folder/'pipeline.joblib').write_bytes(b'corrupt')
    if fault=='untrusted':reference=replace(reference,trust=None)
    failed=InferenceService.synthetic_validation('ridge','ridge',reference,service.dataset_reference,
        dataset_contract=service.dataset,store=store)
    assert_unavailable(failed.predict(*inputs(frame)));load.assert_not_called()


@pytest.mark.parametrize('fault',['schema','dataset','features','dependencies','target'])
def test_incompatible_manifest_is_rejected_before_deserialization(synthetic,monkeypatch,fault):
    import hashlib
    import joblib
    service,store,trust,frame=synthetic
    path=store.versions/trust.version/'manifest.json';m=json.loads(path.read_text())
    if fault=='schema':m['schema_version']='unsupported'
    if fault=='dataset':m['dataset']['dataset_id']='0'*64
    if fault=='features':m['selected_features']=m['selected_features'][::-1]
    if fault=='dependencies':m['dependencies']['python']='0.0'
    if fault=='target':m['target_type']='percentage_return'
    raw=(json.dumps(m,sort_keys=True,indent=2)+'\n').encode();path.write_bytes(raw)
    reviewed=replace(trust,manifest_sha256=hashlib.sha256(raw).hexdigest())
    # This known local test publisher independently reviews its deliberate bad
    # metadata. A matching checksum still cannot bypass compatibility gates.
    loader=Mock(side_effect=AssertionError('No incompatible payload load'));monkeypatch.setattr(joblib,'load',loader)
    failed=InferenceService.synthetic_validation('ridge','ridge',replace(service.reference,trust=reviewed),
        service.dataset_reference,dataset_contract=service.dataset,store=store)
    assert_unavailable(failed.predict(*inputs(frame)));loader.assert_not_called()


def test_invalid_fitted_payload_after_trusted_deserialization_is_unavailable(synthetic,monkeypatch):
    import joblib
    service,store,_,frame=synthetic
    loader=Mock(return_value=object());monkeypatch.setattr(joblib,'load',loader)
    failed=InferenceService.synthetic_validation('ridge','ridge',service.reference,service.dataset_reference,
        dataset_contract=service.dataset,store=store)
    assert_unavailable(failed.predict(*inputs(frame)));loader.assert_called_once()


@pytest.mark.parametrize('family',['random_forest','xgboost'])
def test_nonfinite_reconstructed_price_is_unavailable(tmp_path,cases,monkeypatch,family):
    case,frame=cases[family];service,_,_=fixture_module.publish_case(tmp_path/family,family,case,COMMIT)
    monkeypatch.setattr(service.loaded.pipeline,'predict',lambda x:np.array([1e308]))
    assert_unavailable(service.predict(*inputs(frame,family)))


def test_artifact_specific_subset_still_requires_full_eligibility_contract(tmp_path,cases):
    from src.models.feature_diagnostics import make_ablation_pipeline
    case,frame=cases['ridge'];case=dict(case)
    pipeline=make_ablation_pipeline('ridge',['closing_price_birr'],{'alpha':1.})
    pipeline.fit(case['training_frame'],case['training_frame'].target_price_t_plus_1)
    case['pipeline']=pipeline
    store=ArtifactStore(tmp_path,'synthetic')
    trust=store.publish(version='subset-v1',source_git_commit=COMMIT,**case)
    reference=ArtifactReference(tmp_path,trust.version,'synthetic',trust,selected_features=('closing_price_birr',))
    dataset=DatasetReference(tmp_path/'synthetic-source','synthetic',case['dataset']['dataset_version'])
    service=InferenceService.synthetic_validation('ridge','ridge',reference,dataset,dataset_contract=case['dataset'],store=store)
    request,features=inputs(frame)
    result=service.predict(request,features)
    assert result['status']=='available' and result['provenance']['selected_features']==['closing_price_birr']
    assert_unavailable(service.predict(request,features.drop(columns='volume_ton')))


def test_complete_blend_with_failed_or_misaligned_component_is_unavailable(tmp_path,cases):
    services={family:fixture_module.publish_case(tmp_path/family,family,case,COMMIT)[0] for family,(case,_) in cases.items()}
    frame=cases['ridge'][1];request,features=inputs(frame,FIXED_BLEND_ID)
    blend=FixedBlendService(FIXED_BLEND_ID,FIXED_BLEND_VERSION,services)
    services['random_forest'].error=PredictionUnavailable('missing_artifact','Forecast unavailable: required component is missing.')
    assert_unavailable(blend.predict(request,features))
    services['random_forest'].error=None
    services['random_forest'].dataset['dataset_id']='0'*64
    assert_unavailable(blend.predict(request,features))
    assert_unavailable(FixedBlendService(FIXED_BLEND_ID,'unknown',services).predict(request,features))


def test_complete_fixed_blend_is_same_observation_and_prices(tmp_path,cases):
    services={family:fixture_module.publish_case(tmp_path/family,family,case,COMMIT)[0] for family,(case,_) in cases.items()}
    frame=cases['ridge'][1];request,features=inputs(frame,FIXED_BLEND_ID)
    blend=FixedBlendService(FIXED_BLEND_ID,FIXED_BLEND_VERSION,services)
    result=blend.predict(request,features)
    assert result['status']=='available' and result['namespace']=='synthetic'
    component={family:s.predict(dict(request,requested_model=family),features)['pred_price'] for family,s in services.items()}
    assert result['pred_price']==(.5*component['ridge']+.25*component['random_forest']+.25*component['xgboost'])
    assert result['provenance']['weights']==dict(FIXED_BLEND_WEIGHTS)
    assert result['raw_model_output'] is None and len(result['component_predictions'])==3
    assert_unavailable(forecast_observation(frame.iloc[[0]],FIXED_BLEND_ID,blend))
    for family in services:
        incomplete=FixedBlendService(FIXED_BLEND_ID,FIXED_BLEND_VERSION,{k:v for k,v in services.items() if k!=family})
        assert_unavailable(incomplete.predict(request,features))


def test_production_dependency_mock_consumer_parity_and_no_reload(monkeypatch):
    from test_prediction_availability import configured,observations
    # Reuse explicitly mocked P01 production dependencies, never relabel a
    # synthetic serialized artifact as production or activate any model.
    config,loaded=configured.__wrapped__()
    data=observations(40);eligible=data.iloc[30:].copy()
    contract=config['dataset'];reference=ArtifactReference(ROOT/'models/artifacts',config['trust'].version,'production',config['trust'])
    dataset=DatasetReference(ROOT/'data/processed/versions/ecx-d06-v1','production',contract['dataset_version'],contract['schema_version'])
    service=InferenceService('ridge','ridge',reference,dataset,dataset_contract=contract,store=config['artifact_store'])
    assert service.error is None
    point=forecast_observation(eligible.iloc[[0]],'ridge',service)
    series=engine.get_ml_predictions_for_symbol(eligible,inference_service=service)
    replay=engine.compute_ridge_signal_up_to_t(data,30,inference_service=service)
    assert point['pred_price']==series.iloc[0]==replay['pred_price']
    assert point['model_version']==replay['model_version']==config['trust'].version
    assert point['as_of']==replay['as_of']
    from scripts.lubpaa4_per_trade_analysis import run_per_trade_analysis
    from scripts.fee_hurdle_experiment import run_hurdle_sweep
    for consumer in [run_per_trade_analysis,run_hurdle_sweep]:
        with pytest.raises(PredictionUnavailable,match='D06'):consumer(eligible,'TEST',start_date='',inference_service=service)
    rejected=engine.backtest_strategies(eligible,'TEST',start_date='',feature_path=None,inference_service=service)
    assert rejected['code']=='incompatible_source' and rejected['stats']=={}
    config['artifact_store'].load.assert_called_once()
    poisoned=eligible.copy();poisoned['target_price_t_plus_1']=1e30;poisoned['target_observation_date']='2099-01-01'
    pd.testing.assert_series_equal(series,engine.get_ml_predictions_for_symbol(poisoned,inference_service=service))
    assert list(loaded.pipeline.predict.call_args.args[0].columns)==list(MODEL_INPUT_COLUMNS)
