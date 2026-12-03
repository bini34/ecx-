import copy
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import src.models.artifacts as artifacts
from src.models.artifacts import (ArtifactStore,TrustApproval,ArtifactError,ArtifactTrustError,
    ArtifactIntegrityError,ArtifactCompatibilityError,ArtifactSchemaError,ArtifactPublicationError,
    ArtifactNotFoundError,ArtifactDeserializationError,ArtifactPredictionError,LegacyArtifactError)
from src.target_preparation import MODEL_INPUT_COLUMNS
from src.models.temporal_validation import make_model_pipeline

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('m05_synthetic_fixture',ROOT/'reports/validation/M05/synthetic_fixture.py')
fixture_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture_module)


@pytest.fixture(scope='module')
def cases():
    return {family:fixture_module.make_fixture(family) for family in ('ridge','random_forest','xgboost')}


@pytest.fixture
def package(tmp_path,cases):
    case,validation,expected=cases['ridge'];store=ArtifactStore(tmp_path/'artifacts','synthetic')
    trust=store.publish(version='v1',**case)
    return store,trust,case,validation,expected


def forbid_load(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('Deserialization must not occur before all trust/integrity/compatibility checks')
    monkeypatch.setattr(artifacts.joblib,'load',forbidden)


def change_manifest(store,trust,change):
    path=store.versions/trust.version/'manifest.json'
    m=json.loads(path.read_text(encoding='utf-8'));change(m)
    raw=(json.dumps(m,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    path.write_bytes(raw)
    # Explicit test-controlled review of mutated metadata, not package self-trust.
    return replace(trust,manifest_sha256=hashlib.sha256(raw).hexdigest())


@pytest.mark.parametrize('family',['ridge','random_forest','xgboost'])
def test_complete_pipeline_roundtrip_price_ratio_and_unknown_category_parity(tmp_path,cases,family):
    case,val,expected=cases[family];store=ArtifactStore(tmp_path/family,'synthetic')
    trust=store.publish(version='roundtrip-v1',**case)
    loaded=store.load('roundtrip-v1',trust=trust,dataset=case['dataset'])
    np.testing.assert_allclose(loaded.predict_prices(val),expected,rtol=1e-12,atol=1e-10)
    assert loaded.manifest['target_type']==('direct_price' if family=='ridge' else 'price_ratio')
    assert loaded.manifest['serialization_parity']['passed']
    assert loaded.manifest['training']['n']==len(case['training_frame'])
    assert loaded.manifest['metrics']['scope']=='synthetic_validation'
    assert 'fixture-unseen' not in loaded.pipeline.named_steps['preprocess'].named_transformers_['categories'].categories_[-1]
    reordered=val.copy()[list(reversed(val.columns))]
    reordered['target_price_t_plus_1']=1e12;reordered['target_horizon_calendar_days']=99999
    np.testing.assert_array_equal(loaded.predict_prices(reordered),loaded.predict_prices(val))


def test_m04_subset_pipeline_serializes_but_keeps_full_input_eligibility(tmp_path):
    case,val,expected=fixture_module.make_fixture('ridge',subset=True)
    store=ArtifactStore(tmp_path/'subset','synthetic');trust=store.publish(version='a01',**case)
    with pytest.raises(ArtifactCompatibilityError):store.load('a01',trust=trust,dataset=case['dataset'])
    loaded=store.load('a01',trust=trust,dataset=case['dataset'],features=['closing_price_birr'])
    np.testing.assert_allclose(loaded.predict_prices(val),expected,rtol=1e-12,atol=1e-10)
    bad=val.copy();bad['price_lag_20']=np.nan
    with pytest.raises(ArtifactPredictionError):loaded.predict_prices(bad)


@pytest.mark.parametrize('approval',['absent','empty_provenance','wrong_version','wrong_namespace','bad_pin'])
def test_explicit_independent_trust_required_before_deserialization(package,monkeypatch,approval):
    store,trust,case,_,_=package
    if approval=='absent':trust=None
    elif approval=='empty_provenance':trust=replace(trust,provenance='')
    elif approval=='wrong_version':trust=replace(trust,version='v2')
    elif approval=='wrong_namespace':trust=replace(trust,namespace='production')
    else:trust=replace(trust,manifest_sha256='bad')
    forbid_load(monkeypatch)
    with pytest.raises(ArtifactTrustError):store.load('v1',trust=trust,dataset=case['dataset'])


def test_manifest_hash_is_checked_before_json_or_pickle(package,monkeypatch):
    store,trust,case,_,_=package;(store.versions/'v1/manifest.json').write_bytes(b'broken JSON')
    forbid_load(monkeypatch)
    with pytest.raises(ArtifactIntegrityError):store.load('v1',trust=trust,dataset=case['dataset'])


@pytest.mark.parametrize('change',['flip','truncate','append'])
def test_payload_size_checksum_before_deserialization(package,monkeypatch,change):
    store,trust,case,_,_=package;path=store.versions/'v1/pipeline.joblib';raw=path.read_bytes()
    path.write_bytes((bytes([raw[0]^1])+raw[1:]) if change=='flip' else raw[:-1] if change=='truncate' else raw+b'extra')
    forbid_load(monkeypatch)
    with pytest.raises(ArtifactIntegrityError):store.load('v1',trust=trust,dataset=case['dataset'])


@pytest.mark.parametrize('change',['schema','dependency','code','feature_order','future_feature','dataset','target',
    'encoded_count','encoder_categories','scaler_count','cutoff','namespace','version','timestamp','payload_path','extra_field','training_code','dataset_version'])
def test_incompatible_manifests_fail_before_deserialization(package,monkeypatch,change):
    store,trust,case,_,_=package
    def mutate(m):
        if change=='schema':m['schema_version']='legacy-v0'
        if change=='dependency':m['dependencies']['scikit-learn']='0.0.0'
        if change=='code':m['code_sha256']['src/models/temporal_validation.py']='0'*64
        if change=='feature_order':m['selected_features'][0:2]=m['selected_features'][1::-1]
        if change=='future_feature':m['selected_features'][0]='target_price_t_plus_1'
        if change=='dataset':m['dataset']['dataset_id']='0'*64
        if change=='target':m['target_type']='price_ratio'
        if change=='encoded_count':m['pipeline']['encoded_feature_count']+=1
        if change=='encoder_categories':m['pipeline']['preprocessing']['categories']['categories'][0].append('FUTURE')
        if change=='scaler_count':m['pipeline']['preprocessing']['numeric']['samples_seen']+=1
        if change=='cutoff':m['training']['target_date_range'][1]='2025-01-02'
        if change=='namespace':m['namespace']='production'
        if change=='version':m['version']='different'
        if change=='timestamp':m['created_at_utc']='not-a-timestamp'
        if change=='payload_path':m['payload']['filename']='../../models/saved/model_metadata.joblib'
        if change=='extra_field':m['unsafe_optional_fallback']=True
        if change=='training_code':m['training_code_sha256']['reports/validation/M05/synthetic_fixture.py']=123
        if change=='dataset_version':m['dataset']['dataset_version']=123
    trust=change_manifest(store,trust,mutate);forbid_load(monkeypatch)
    with pytest.raises(ArtifactError):store.load('v1',trust=trust,dataset=case['dataset'])


def test_wrong_expected_dataset_or_features_fails_before_deserialization(package,monkeypatch):
    store,trust,case,_,_=package;wrong=copy.deepcopy(case['dataset']);wrong['dataset_id']='0'*64
    forbid_load(monkeypatch)
    with pytest.raises(ArtifactCompatibilityError):store.load('v1',trust=trust,dataset=wrong)
    with pytest.raises(ArtifactCompatibilityError):store.load('v1',trust=trust,dataset=case['dataset'],features=['closing_price_birr'])


def test_duplicate_json_keys_and_nonfinite_json_are_rejected(package,monkeypatch):
    store,trust,case,_,_=package;path=store.versions/'v1/manifest.json'
    forbid_load(monkeypatch)
    for raw in [b'{"version":"a","version":"b"}',b'{"x":NaN}']:
        path.write_bytes(raw);pin=replace(trust,manifest_sha256=hashlib.sha256(raw).hexdigest())
        with pytest.raises(ArtifactSchemaError):store.load('v1',trust=pin,dataset=case['dataset'])


def test_trusted_but_invalid_pickle_has_explicit_error_no_fallback(package):
    store,trust,case,_,_=package;raw=b'not a pickle'
    (store.versions/'v1/pipeline.joblib').write_bytes(raw)
    def mutate(m):m['payload'].update(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    trust=change_manifest(store,trust,mutate)
    with pytest.raises(ArtifactDeserializationError):store.load('v1',trust=trust,dataset=case['dataset'])


def test_payload_is_loaded_from_verified_bytes_not_a_second_path_read(package,monkeypatch):
    store,trust,case,val,expected=package;original=artifacts.joblib.load
    def swap_after_verification(stream,*args,**kwargs):
        assert hasattr(stream,'read')
        (store.versions/'v1/pipeline.joblib').write_bytes(b'changed after verification')
        return original(stream,*args,**kwargs)
    monkeypatch.setattr(artifacts.joblib,'load',swap_after_verification)
    loaded=store.load('v1',trust=trust,dataset=case['dataset'])
    np.testing.assert_allclose(loaded.predict_prices(val),expected,rtol=1e-12,atol=1e-10)


def test_existing_version_is_never_overwritten_or_implicitly_activated(package):
    store,trust,case,_,_=package;path=store.versions/'v1';before={p.name:p.read_bytes() for p in path.iterdir()}
    with pytest.raises(ArtifactPublicationError):store.publish(version='v1',**case)
    assert before=={p.name:p.read_bytes() for p in path.iterdir()}
    assert not (store.home/'active.json').exists()


@pytest.mark.parametrize('version',['../escape','a/b','a\\b','..','CON','NUL','v1.','', 'v'*65])
def test_invalid_version_paths_are_rejected(tmp_path,cases,version):
    store=ArtifactStore(tmp_path/'store','synthetic')
    with pytest.raises(ArtifactSchemaError):store.publish(version=version,**cases['ridge'][0])
    assert not store.home.exists()


def test_publication_failure_cleans_own_stage_and_preserves_previous_version(package,monkeypatch):
    store,trust,case,_,_=package
    original=Path.rename
    def fail_rename(path,target):
        if path.name.startswith('.staging-'):raise OSError('simulated rename failure')
        return original(path,target)
    monkeypatch.setattr(Path,'rename',fail_rename)
    with pytest.raises(ArtifactPublicationError):store.publish(version='v2',**case)
    assert (store.versions/'v1').is_dir() and not (store.versions/'v2').exists()
    assert not list(store.versions.glob('.staging-*')) and not (store.home/'.writer.lock').exists()


def test_writer_lock_is_respected_not_broken_or_removed(package):
    store,_,case,_,_=package;lock=store.home/'.writer.lock';lock.write_text('another writer')
    with pytest.raises(ArtifactPublicationError):store.publish(version='v2',**case)
    assert lock.read_text()=='another writer' and not (store.versions/'v2').exists()


def test_activation_compare_and_swap_and_trusted_rollback(package):
    store,t1,case,val,expected=package;t2=store.publish(version='v2',**case)
    with pytest.raises(ArtifactNotFoundError):store.load_active(trust=t1,dataset=case['dataset'])
    store.activate('v1',trust=t1,dataset=case['dataset'])
    with pytest.raises(ArtifactPublicationError):store.activate('v2',trust=t2,dataset=case['dataset'])
    store.activate('v2',trust=t2,dataset=case['dataset'],expected_active='v1')
    with pytest.raises(ArtifactTrustError):store.rollback(trust=t2,dataset=case['dataset'],expected_active='v2')
    store.rollback(trust=t1,dataset=case['dataset'],expected_active='v2')
    pointer=json.loads((store.home/'active.json').read_text())
    assert pointer['current']['version']=='v1' and pointer['previous']['version']=='v2'
    np.testing.assert_allclose(store.load_active(trust=t1,dataset=case['dataset']).predict_prices(val),expected,rtol=1e-12,atol=1e-10)
    assert (store.versions/'v1').is_dir() and (store.versions/'v2').is_dir()


def test_failed_activation_leaves_active_pointer_unchanged(package,monkeypatch):
    store,t1,case,_,_=package;t2=store.publish(version='v2',**case)
    store.activate('v1',trust=t1,dataset=case['dataset']);old=(store.home/'active.json').read_bytes()
    def fail_replace(*args):raise OSError('simulated atomic pointer failure')
    monkeypatch.setattr(artifacts.os,'replace',fail_replace)
    with pytest.raises(ArtifactPublicationError):store.activate('v2',trust=t2,dataset=case['dataset'],expected_active='v1')
    assert (store.home/'active.json').read_bytes()==old
    assert not list(store.home.glob('.active-*.tmp'))


def test_active_pointer_is_not_a_trust_source(package):
    store,trust,case,_,_=package;store.activate('v1',trust=trust,dataset=case['dataset'])
    with pytest.raises(ArtifactTrustError):store.load_active(dataset=case['dataset'])
    path=store.home/'active.json';pointer=json.loads(path.read_text());pointer['current']['version']='../../escape'
    path.write_text(json.dumps(pointer))
    with pytest.raises(ArtifactSchemaError):store.load_active(trust=trust,dataset=case['dataset'])


def test_legacy_artifacts_and_synthetic_models_directory_rejected_before_unpickling(monkeypatch):
    forbid_load(monkeypatch)
    for path in [ROOT/'models/saved',ROOT/'models/saved/ridge_regression.joblib']:
        with pytest.raises(LegacyArtifactError):ArtifactStore(path)
    with pytest.raises(ArtifactCompatibilityError):ArtifactStore(ROOT/'models/artifacts','synthetic')


def test_synthetic_namespace_cannot_be_promoted_to_production(tmp_path,cases):
    case,_,_=cases['ridge'];store=ArtifactStore(tmp_path/'store','production')
    with pytest.raises(ArtifactCompatibilityError):store.publish(version='v1',**case)
    assert not store.home.exists()
    real_context=artifacts.d06_dataset_contract()
    fake=dict(case,dataset=real_context,metrics={'scope':'development_validation'})
    with pytest.raises(ArtifactCompatibilityError,match='lineage'):store.publish(version='v1',**fake)
    assert not store.home.exists()


def test_synthetic_package_copied_to_production_fails_before_deserialization(package,tmp_path,monkeypatch):
    store,trust,case,_,_=package;production=ArtifactStore(tmp_path/'production-copy','production')
    import shutil
    shutil.copytree(store.versions/'v1',production.versions/'v1')
    wrong=replace(trust,namespace='production');forbid_load(monkeypatch)
    with pytest.raises(ArtifactError):production.load('v1',trust=wrong,dataset=artifacts.d06_dataset_contract())


def test_missing_and_oversized_artifacts_have_explicit_errors(package,monkeypatch):
    store,trust,case,_,_=package
    with pytest.raises(ArtifactNotFoundError):store.load('missing',trust=replace(trust,version='missing'),dataset=case['dataset'])
    monkeypatch.setattr(artifacts,'MAX_MANIFEST_BYTES',1)
    with pytest.raises(ArtifactIntegrityError):store.load('v1',trust=trust,dataset=case['dataset'])


def test_only_complete_fitted_pipelines_are_published(tmp_path,cases):
    case,_,_=cases['ridge'];store=ArtifactStore(tmp_path/'store','synthetic')
    for model in [case['pipeline'].named_steps['model'],make_model_pipeline('ridge')]:
        with pytest.raises(ArtifactCompatibilityError):store.publish(version='v1',**dict(case,pipeline=model))
    assert not store.home.exists()


def test_training_sample_counts_dates_and_metric_scope_are_checked(tmp_path,cases):
    case,_,_=cases['ridge'];store=ArtifactStore(tmp_path/'store','synthetic')
    with pytest.raises(ArtifactCompatibilityError):store.publish(version='bad-count',**dict(case,training_frame=case['training_frame'].iloc[:-1]))
    bad=case['training_frame'].copy();bad.loc[bad.index[-1],'target_observation_date']=pd.Timestamp('2025-01-01')
    with pytest.raises(ArtifactCompatibilityError):store.publish(version='bad-date',**dict(case,training_frame=bad))
    with pytest.raises(ArtifactSchemaError):store.publish(version='bad-scope',**dict(case,metrics={'scope':'development_validation'}))


@pytest.mark.parametrize('change',['missing_feature','nan','infinity','string_numeric','missing_category','zero_current','empty','bad_output','nonfinite_output','wrong_shape'])
def test_loaded_predictions_fail_explicitly_without_fallback(package,change,monkeypatch):
    store,trust,case,val,_=package;model=store.load('v1',trust=trust,dataset=case['dataset']);bad=val.copy()
    if change=='missing_feature':bad=bad.drop(columns='price_lag_20')
    if change=='nan':bad.loc[bad.index[0],'price_lag_1']=np.nan
    if change=='infinity':bad.loc[bad.index[0],'volume_ton']=np.inf
    if change=='string_numeric':bad['volume_ton']='1'
    if change=='missing_category':bad.loc[bad.index[0],'origin']=None
    if change=='zero_current':bad.loc[bad.index[0],'closing_price_birr']=0
    if change=='empty':bad=bad.iloc[:0]
    if change=='bad_output':monkeypatch.setattr(model.pipeline,'predict',lambda frame:np.full(len(frame),-1.))
    if change=='nonfinite_output':monkeypatch.setattr(model.pipeline,'predict',lambda frame:np.full(len(frame),np.inf))
    if change=='wrong_shape':monkeypatch.setattr(model.pipeline,'predict',lambda frame:np.ones((len(frame),1)))
    with pytest.raises(ArtifactPredictionError):model.predict_prices(bad)


def test_ratio_reconstruction_overflow_is_an_explicit_prediction_failure(tmp_path,cases,monkeypatch):
    case,val,_=cases['random_forest'];store=ArtifactStore(tmp_path/'ratios','synthetic')
    trust=store.publish(version='ratio',**case);model=store.load('ratio',trust=trust,dataset=case['dataset'])
    monkeypatch.setattr(model.pipeline,'predict',lambda frame:np.full(len(frame),1e308))
    with pytest.raises(ArtifactPredictionError):model.predict_prices(val)


def test_symlink_paths_rejected_before_deserialization(package,monkeypatch):
    store,trust,case,_,_=package;original=Path.is_symlink;payload=store.versions/'v1/pipeline.joblib'
    monkeypatch.setattr(Path,'is_symlink',lambda path:path==payload or original(path))
    forbid_load(monkeypatch)
    with pytest.raises(ArtifactIntegrityError):store.load('v1',trust=trust,dataset=case['dataset'])


def test_deserialized_legacy_object_cannot_masquerade_as_full_pipeline(package,monkeypatch):
    store,trust,case,_,_=package
    monkeypatch.setattr(artifacts.joblib,'load',lambda stream:case['pipeline'].named_steps['model'])
    with pytest.raises(ArtifactCompatibilityError):store.load('v1',trust=trust,dataset=case['dataset'])


def test_nonfinite_metrics_are_rejected_not_replaced_with_zero(tmp_path,cases):
    case,_,_=cases['ridge'];store=ArtifactStore(tmp_path/'store','synthetic')
    with pytest.raises(ArtifactSchemaError):store.publish(version='bad-metrics',**dict(case,metrics={'scope':'synthetic_validation','mae':np.nan}))
    assert not store.home.exists()


def test_failed_serialization_never_creates_a_published_version(tmp_path,cases,monkeypatch):
    case,_,_=cases['ridge'];store=ArtifactStore(tmp_path/'store','synthetic')
    def fail(*args,**kwargs):raise OSError('simulated serialization failure')
    monkeypatch.setattr(artifacts.joblib,'dump',fail)
    with pytest.raises(ArtifactPublicationError):store.publish(version='bad',**case)
    assert not store.home.exists()


@pytest.mark.parametrize('component',['scaler','encoder'])
def test_preprocessing_refit_on_other_rows_cannot_claim_original_training_provenance(tmp_path,cases,component):
    case,_,_=cases['ridge'];pipeline=copy.deepcopy(case['pipeline']);wrong=case['training_frame'].copy()
    if component=='scaler':wrong['volume_ton']*=100
    else:wrong['origin']='UNSEEN_FUTURE_CATEGORY'
    pipeline.named_steps['preprocess'].fit(pipeline.named_steps['inputs'].transform(wrong))
    store=ArtifactStore(tmp_path/'store','synthetic')
    with pytest.raises(ArtifactCompatibilityError):store.publish(version='leaked',**dict(case,pipeline=pipeline))
    assert not store.home.exists()


def test_missing_dependency_is_explicit_and_precedes_deserialization(package,monkeypatch):
    store,trust,case,_,_=package
    def missing(name):raise artifacts.PackageNotFoundError(name)
    monkeypatch.setattr(artifacts,'package_version',missing);forbid_load(monkeypatch)
    with pytest.raises(ArtifactCompatibilityError,match='not installed'):store.load('v1',trust=trust,dataset=case['dataset'])


def test_missing_pipeline_source_is_explicit_and_precedes_deserialization(package,monkeypatch):
    store,trust,case,_,_=package;original=Path.read_bytes
    def missing(path):
        if path.name=='requirements.lock.txt':raise OSError('missing lock')
        return original(path)
    monkeypatch.setattr(Path,'read_bytes',missing);forbid_load(monkeypatch)
    with pytest.raises(ArtifactCompatibilityError,match='unavailable'):store.load('v1',trust=trust,dataset=case['dataset'])


def test_stage_creation_failure_is_explicit_and_releases_lock(package,monkeypatch):
    store,_,case,_,_=package;original=Path.mkdir
    def fail(path,*args,**kwargs):
        if path.name.startswith('.staging-'):raise OSError('no staging space')
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'mkdir',fail)
    with pytest.raises(ArtifactPublicationError):store.publish(version='v2',**case)
    assert not (store.versions/'v2').exists() and not (store.home/'.writer.lock').exists()


def test_lock_cleanup_failure_reports_committed_inactive_state_without_rollback_claim(package,monkeypatch):
    store,trust,case,_,_=package;store.activate('v1',trust=trust,dataset=case['dataset'])
    before=(store.home/'active.json').read_bytes();original=Path.unlink
    def fail(path,*args,**kwargs):
        if path.name=='.writer.lock':raise OSError('simulated cleanup failure')
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'unlink',fail)
    with pytest.raises(ArtifactPublicationError,match='inspect committed state'):store.publish(version='v2',**case)
    assert (store.versions/'v2/manifest.json').exists()
    assert (store.home/'active.json').read_bytes()==before


def test_reload_in_fresh_process_has_no_training_or_fixture_module_dependency(package,tmp_path):
    store,trust,case,val,expected=package
    val.to_csv(tmp_path/'inputs.csv',index=False,float_format='%.17g')
    (tmp_path/'context.json').write_text(json.dumps(case['dataset']))
    code="""import json,sys,pandas as pd
from src.models.artifacts import ArtifactStore,TrustApproval
root,context,inputs,pin=sys.argv[1:]
d=json.load(open(context));s=ArtifactStore(root,'synthetic')
t=TrustApproval('synthetic','v1',pin,'Parent test independently created this local synthetic fixture')
p=s.load('v1',trust=t,dataset=d).predict_prices(pd.read_csv(inputs,float_precision='round_trip',keep_default_na=False))
print(json.dumps(p.tolist()))
"""
    result=subprocess.run([sys.executable,'-c',code,str(store.root),str(tmp_path/'context.json'),str(tmp_path/'inputs.csv'),trust.manifest_sha256],
        cwd=ROOT,capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stderr
    np.testing.assert_allclose(json.loads(result.stdout),expected,rtol=1e-12,atol=1e-10)
