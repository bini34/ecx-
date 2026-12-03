import ast
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.target_preparation import MODEL_INPUT_COLUMNS,CATEGORICAL_INPUTS
from src.models.artifacts import (ArtifactStore,TrustApproval,LoadedArtifact,ARTIFACT_SCHEMA_VERSION,
    ArtifactNotFoundError,ArtifactIntegrityError,ArtifactCompatibilityError,ArtifactTrustError,
    ArtifactSchemaError,ArtifactDeserializationError,ArtifactPredictionError)
from src.models.prediction_availability import (PredictionUnavailable,NO_MODEL_REASON,
    explicit_persistence_forecast,no_production_models)
import src.simulation.trading_engine as engine

ROOT=Path(__file__).resolve().parents[1]


def observations(n=40,symbol='TEST',warehouse='W'):
    dates=pd.date_range('2023-01-01',periods=n)
    d=pd.DataFrame({c:np.arange(n,dtype=float)+1 for c in MODEL_INPUT_COLUMNS})
    for c in CATEGORICAL_INPUTS:d[c]='fixture'
    d['symbol']=symbol;d['warehouse']=warehouse;d['production_year']=2017
    d['trade_date']=dates;d['closing_price_birr']=3400+17*np.arange(n,dtype=float)
    d['price_birr_per_kg']=d.closing_price_birr/17
    instrument=json.dumps([symbol,warehouse,2017],separators=(',',':'))
    d['instrument_id']=instrument
    d['observation_id']=[json.dumps([date.date().isoformat(),symbol,warehouse,2017],separators=(',',':')) for date in dates]
    d['history_observations']=np.arange(n);d['feature_eligible']=d.history_observations.ge(30)
    d['prediction_cutoff']='after_close_all_records_received'
    return d


@pytest.fixture
def configured():
    # Explicit dependency mocks, not activated/published synthetic production models.
    dataset=json.loads((ROOT/'reports/validation/M05/approved_dataset_contract.json').read_text())
    trust=TrustApproval('production','unit-mock','a'*64,'Test dependency mock only, no real artifact')
    pipeline=Mock();pipeline.predict.side_effect=lambda frame:frame.closing_price_birr.to_numpy()+75
    loaded=LoadedArtifact(dict(namespace='production',schema_version=ARTIFACT_SCHEMA_VERSION,
        model_family='ridge',version=trust.version,target_type='direct_price',dataset=dataset),pipeline)
    store=Mock(spec=ArtifactStore);store.namespace='production';store.load.return_value=loaded
    return dict(artifact_store=store,trust=trust,dataset=dataset),loaded


def isolated_backtest(monkeypatch):
    original=engine.os.path.exists
    monkeypatch.setattr(engine.os.path,'exists',lambda p:False if str(p).replace('\\','/').endswith('/data/processed/ecx_coffee_features.csv') else original(p))


def test_no_default_model_never_loads_legacy_or_discovers_synthetic(monkeypatch):
    import joblib
    loader=Mock(side_effect=AssertionError('No deserialization allowed'))
    monkeypatch.setattr(joblib,'load',loader)
    models,state=no_production_models()
    assert models=={} and state['status']=='unavailable' and state['pred_price'] is None
    with pytest.raises(PredictionUnavailable,match='no compatible trained model'):
        engine.get_ml_predictions_for_symbol(observations().iloc[30:])
    loader.assert_not_called()


@pytest.mark.parametrize('model_error,code',[
    (ArtifactNotFoundError('missing manifest'),'missing_artifact'),
    (ArtifactNotFoundError('missing payload'),'missing_artifact'),
    (ArtifactIntegrityError('sensitive internal checksum path'),'corrupt_artifact'),
    (ArtifactCompatibilityError('legacy schema'),'incompatible_model'),
    (ArtifactTrustError('unapproved'),'untrusted_model'),
    (ArtifactSchemaError('bad manifest'),'invalid_artifact_schema'),
    (ArtifactDeserializationError('bad pickle'),'model_load_error'),
    (ArtifactPredictionError('model error'),'prediction_error'),
    (RuntimeError('INTERNAL_STACK_TRACE_SENTINEL'),'prediction_error')])
def test_model_failures_are_explicit_sanitized_and_never_prices(configured,model_error,code):
    config,_=configured;config['artifact_store'].load.side_effect=model_error
    with pytest.raises(PredictionUnavailable) as caught:
        engine.get_ml_predictions_for_symbol(observations().iloc[30:],**config)
    result=caught.value.result()
    assert result['code']==code and result['status']=='unavailable'
    assert all(result[k] is None for k in ['pred_price','pred_return','signal','confidence','prediction_interval'])
    assert 'INTERNAL' not in result['reason'] and 'sensitive' not in result['reason']


@pytest.mark.parametrize('change,code',[
    ('missing_feature','missing_features'),('short_history','insufficient_history'),
    ('missing_history','incompatible_feature_schema'),('missing_current','missing_current_price'),
    ('zero_current','invalid_current_price'),('infinite_current','invalid_current_price'),
    ('nan_feature','invalid_model_input'),('infinite_feature','invalid_model_input'),
    ('numeric_string','invalid_model_input'),('missing_category','invalid_model_input'),
    ('ineligible','ineligible_features'),('unknown_eligibility','ineligible_features'),
    ('missing_identity','invalid_identity'),('wrong_identity','invalid_identity')])
def test_input_failures_do_not_predict_or_fill(configured,change,code):
    config,loaded=configured;d=observations().iloc[30:].copy()
    if change=='missing_feature':d=d.drop(columns='price_lag_20')
    if change=='short_history':d['history_observations']=29
    if change=='missing_history':d=d.drop(columns='history_observations')
    if change=='missing_current':d.loc[d.index[0],'closing_price_birr']=np.nan
    if change=='zero_current':d.loc[d.index[0],'closing_price_birr']=0
    if change=='infinite_current':d.loc[d.index[0],'closing_price_birr']=np.inf
    if change=='nan_feature':d.loc[d.index[0],'price_lag_20']=np.nan
    if change=='infinite_feature':d.loc[d.index[0],'market_vwap']=np.inf
    if change=='numeric_string':d['volume_ton']='1'
    if change=='missing_category':d.loc[d.index[0],'origin']=None
    if change=='ineligible':d['feature_eligible']=False
    if change=='unknown_eligibility':d['feature_eligible']=pd.Series(pd.NA,index=d.index,dtype='boolean')
    if change=='missing_identity':d.loc[d.index[0],'instrument_id']=None
    if change=='wrong_identity':d.loc[d.index[0],'instrument_id']='wrong'
    with pytest.raises(PredictionUnavailable) as caught:engine.get_ml_predictions_for_symbol(d,**config)
    assert caught.value.code==code
    loaded.pipeline.predict.assert_not_called();config['artifact_store'].load.assert_not_called()


@pytest.mark.parametrize('output',[np.nan,np.inf,-np.inf,-1.,0.])
def test_nonfinite_or_nonpositive_model_outputs_never_escape(configured,output):
    config,loaded=configured;loaded.pipeline.predict.side_effect=lambda frame:np.full(len(frame),output)
    with pytest.raises(PredictionUnavailable):engine.get_ml_predictions_for_symbol(observations().iloc[30:],**config)


def test_prediction_exception_does_not_become_shifted_or_persistence(configured):
    config,loaded=configured;loaded.pipeline.predict.side_effect=RuntimeError('private traceback')
    with pytest.raises(PredictionUnavailable) as caught:engine.get_ml_predictions_for_symbol(observations().iloc[30:],**config)
    assert caught.value.result()['pred_price'] is None
    assert 'private' not in caught.value.reason


def test_success_uses_exact_M05_store_trust_and_preserves_index(configured):
    config,loaded=configured;d=observations().iloc[30:];before=d.copy(deep=True)
    result=engine.get_ml_predictions_for_symbol(d,**config)
    np.testing.assert_array_equal(result,d.closing_price_birr+75)
    assert result.index.equals(d.index)
    config['artifact_store'].load.assert_called_once_with(config['trust'].version,trust=config['trust'],dataset=config['dataset'])
    pd.testing.assert_frame_equal(d,before)


def test_synthetic_and_untrusted_sources_cannot_serve(configured):
    config,loaded=configured;config['artifact_store'].namespace='synthetic'
    with pytest.raises(PredictionUnavailable,match='synthetic or unapproved'):engine.get_ml_predictions_for_symbol(observations().iloc[30:],**config)
    config['artifact_store'].load.assert_not_called()
    config['artifact_store'].namespace='production';config['trust']=None
    with pytest.raises(PredictionUnavailable):engine.get_ml_predictions_for_symbol(observations().iloc[30:],**config)
    loaded.pipeline.predict.assert_not_called()


@pytest.mark.parametrize('change',['family','namespace'])
def test_no_model_component_substitution(configured,change):
    config,loaded=configured
    loaded.manifest['model_family' if change=='family' else 'namespace']='random_forest' if change=='family' else 'synthetic'
    with pytest.raises(PredictionUnavailable):engine.get_ml_predictions_for_symbol(observations().iloc[30:],**config)
    loaded.pipeline.predict.assert_not_called()


def test_bare_legacy_estimator_is_rejected_not_fitted_or_loaded():
    legacy=Mock()
    with pytest.raises(PredictionUnavailable,match='legacy'):engine.get_ml_predictions_for_symbol(observations().iloc[30:],ridge=legacy,meta={})
    legacy.predict.assert_not_called()


def test_missing_or_mixed_instrument_never_substituted(configured):
    config,loaded=configured
    with pytest.raises(PredictionUnavailable):engine.get_ml_predictions_for_symbol(observations().iloc[:0],**config)
    mixed=pd.concat([observations().iloc[30:],observations(40,warehouse='OTHER').iloc[30:]])
    with pytest.raises(PredictionUnavailable,match='select one instrument'):engine.get_ml_predictions_for_symbol(mixed,**config)
    loaded.pipeline.predict.assert_not_called()


def test_explicit_persistence_is_labeled_and_never_an_ML_error_fallback():
    d=observations(1)
    result=explicit_persistence_forecast(d)
    assert result['kind']=='persistence' and 'not a trained ML' in result['label']
    assert result['pred_price']==d.closing_price_birr.iloc[-1] and result['pred_return']==0
    assert result['confidence'] is None and result['prediction_interval'] is None
    with pytest.raises(PredictionUnavailable):engine.get_ml_predictions_for_symbol(d)
    d.loc[0,'closing_price_birr']=np.nan
    with pytest.raises(PredictionUnavailable):explicit_persistence_forecast(d)


def test_replay_unavailable_is_not_HOLD_zero_return_or_current_price():
    r=engine.compute_ridge_signal_up_to_t(observations(),35)
    assert r['status']=='unavailable' and r['pred_price'] is None
    assert r['signal'] is None and r['pred_return'] is None
    assert r['confidence'] is None and r['prediction_interval'] is None


def test_empty_replay_reports_missing_instrument_without_asserting():
    r=engine.compute_ridge_signal_up_to_t(observations(0),0)
    assert r['code']=='missing_instrument' and r['status']=='unavailable'
    assert r['pred_price'] is None and r['curr_price'] is None and r['signal'] is None


def test_feature_complete_mock_inference_replay_is_invariant_to_future_rows(configured):
    config,loaded=configured;d=observations()
    for t in [30,32,35]:
        original=engine.compute_ridge_signal_up_to_t(d,t,**config)
        changed=d.copy();changed.loc[t+1:,'closing_price_birr']=999999.
        replay=engine.compute_ridge_signal_up_to_t(changed,t,**config)
        assert original==replay and original['status']=='available' and original['signal']=='BUY'
        assert original['pred_price']==d.loc[t,'closing_price_birr']+75
        used=loaded.pipeline.predict.call_args.args[0]
        assert used.index.tolist()==[t] and list(used.columns)==list(MODEL_INPUT_COLUMNS)
        assert used.closing_price_birr.iloc[0]==d.loc[t,'closing_price_birr'] and len(used)==1


def test_backtest_omits_invalid_ML_results_preserving_non_ML_strategies(monkeypatch):
    from t03_support import source_for_prices,signal_service
    source=source_for_prices(3400-17*np.arange(40),symbol='TEST')
    missing=engine.backtest_strategies(source,'TEST',start_date='2023-01-01',execute=True)
    assert missing['status']=='partial' and missing['ml_status']['status']=='unavailable'
    assert missing['ml_trades'] is None and missing['equity_df'].ML_Signal_Strategy.isna().all()
    assert 'ML Signal Strategy (Ridge)' not in missing['stats']
    assert set(missing['stats'])=={'SMA Crossover (7/21)','RSI Mean Reversion'}
    assert missing['benchmark_status']['code']=='insufficient_cash'
    service=signal_service(source,mode='buy')
    available=engine.backtest_strategies(source,'TEST',start_date='2023-01-01',execute=True,inference_service=service,model_id='ridge')
    assert available['status']=='completed' and available['ml_trades']>0
    for column in ['Buy_and_Hold','SMA_Crossover','RSI_Strategy']:
        pd.testing.assert_series_equal(missing['equity_df'][column],available['equity_df'][column])
    for key in missing['stats']:assert missing['stats'][key]==available['stats'][key]



def test_backtest_missing_symbol_and_sparse_symbol_never_become_market_average(monkeypatch):
    from t03_support import source_for_prices
    from src.simulation.backtest_data import BacktestSource
    first=source_for_prices([3000.,3010.,3020.],symbol='TEST')
    other=source_for_prices(np.linspace(4000.,5000.,40),symbol='OTHER')
    daily=pd.concat([first._features,other._features]).sort_values('trade_date',kind='stable').reset_index(drop=True)
    source=BacktestSource.synthetic_validation(daily)
    missing=engine.backtest_strategies(source,'MISSING',start_date='2023-01-01',execute=True)
    assert missing['code']=='missing_instrument' and missing['equity_df'].empty and missing['stats']=={}
    sparse=engine.backtest_strategies(source,'TEST',start_date='2023-01-01',execute=True)
    assert sparse['window_rows']==3 and len(sparse['equity_df'])==3 # initial NAV retained
    assert sparse['ml_status']['status']=='unavailable'
    assert all(e.get('order',{}).get('instrument_id',source.resolve('TEST'))==source.resolve('TEST') for e in sparse['execution_events'])



def test_backtest_rejects_nonfinite_forecasts_as_an_unavailable_run(monkeypatch):
    from t03_support import source_for_prices,signal_service
    source=source_for_prices(np.linspace(3000.,4000.,40),symbol='TEST')
    service=signal_service(source);original=service.predict.side_effect
    def invalid(*args):
        result=original(*args);result['pred_price']=np.nan;result['pred_return']=np.nan;return result
    service.predict.side_effect=invalid
    result=engine.backtest_strategies(source,'TEST',start_date='2023-01-01',execute=True,inference_service=service,model_id='ridge')
    assert result['ml_status']['code']=='invalid_model_output' and result['ml_trades'] is None
    assert 'ML Signal Strategy (Ridge)' not in result['stats']



def test_research_consumers_abort_explicitly_before_reporting_or_exporting():
    from scripts.fee_hurdle_experiment import run_hurdle_sweep
    from scripts.lubpaa4_per_trade_analysis import run_per_trade_analysis
    for consumer in [run_hurdle_sweep,run_per_trade_analysis]:
        with pytest.raises(PredictionUnavailable):consumer(observations(),symbol='TEST',start_date='2023-01-01')


def test_multi_contract_consumer_aborts_before_stats_trade_analysis_or_export(monkeypatch):
    import scripts.oos_multi_contract as research
    from src.simulation.backtest_data import BacktestSource
    from t03_support import source_for_prices
    source=source_for_prices(np.linspace(3000.,4000.,40),symbol='TEST')
    read=Mock(return_value=source)
    monkeypatch.setattr(BacktestSource,'from_d06',read)
    backtest=Mock(side_effect=AssertionError('No implicit real strategy evaluation'))
    trades=Mock(side_effect=AssertionError('No deferred strategy transactions'))
    export=Mock(side_effect=AssertionError('No unavailable performance publication'))
    monkeypatch.setattr(research,'backtest_strategies',backtest)
    monkeypatch.setattr(research,'run_per_trade_analysis',trades)
    monkeypatch.setattr(pd.DataFrame,'to_csv',export)
    with pytest.raises(PredictionUnavailable,match='T06'):research.main()
    read.assert_called_once();backtest.assert_not_called();trades.assert_not_called();export.assert_not_called()



def test_no_fabricated_multipliers_deserialization_or_forecast_bands_in_live_sources():
    app=(ROOT/'app/dashboard.py').read_text(encoding='utf-8')
    trading=(ROOT/'src/simulation/trading_engine.py').read_text(encoding='utf-8')
    for source in [app,trading]:
        assert 'joblib.load' not in source
        for multiplier in ['1.001','1.002','1.005']:assert multiplier not in source
    forecast=app[app.index('# MODULE 3:'):app.index('# MODULE 4:')]
    assert 'error_y' not in forecast and 'approx_band' not in forecast and 'BDay' not in forecast
    tree=ast.parse(trading)
    helper=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_ml_predictions_for_symbol')
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='explicit_persistence_forecast' for n in ast.walk(helper))


def test_affected_app_pages_show_unavailable_without_loading_weights_and_manual_trading_works(monkeypatch):
    import joblib
    from streamlit.testing.v1 import AppTest
    loader=Mock(side_effect=AssertionError('Legacy/synthetic model loading is forbidden'))
    monkeypatch.setattr(joblib,'load',loader)
    at=AppTest.from_file(str(ROOT/'app/dashboard.py'),default_timeout=90).run()
    assert not at.exception
    options=at.sidebar.radio[0].options
    at.sidebar.radio[0].set_value(options[2]).run()
    assert not at.exception and any(NO_MODEL_REASON in m.value for m in at.info)
    for choice in at.selectbox[1].options:
        at.selectbox[1].set_value(choice).run()
        assert not at.exception
        assert all('Forecast' not in m.label and 'Dispersion' not in m.label for m in at.metric)
        for chart in at.get('plotly_chart'):
            spec=json.loads(chart.proto.spec)
            assert [trace['name'] for trace in spec['data']]==['Stored historical closing prices']
            assert all('error_y' not in trace for trace in spec['data'])
    at.sidebar.radio[0].set_value(options[3]).run()
    from src.simulation.backtest_data import BacktestSource
    source=BacktestSource.from_d06()
    keys=source.instruments().sort_values(['symbol','warehouse','production_year']).instrument_id.tolist()
    selected=next(key for key in keys if len(source.observations(key,'2025-01-01'))>=3
        and source.observations(key,'2025-01-01').closing_price_birr.iloc[:2].notna().all())
    next(n for n in at.selectbox if n.key=='replay_cfg_sym').select_index(keys.index(selected)).run()
    assert not at.exception and any(NO_MODEL_REASON in m.value for m in at.info)
    next(n for n in at.number_input if n.key=='replay_order_vol').set_value(.1).run()
    next(b for b in at.button if b.key=='replay_btn_confirm').click().run()
    next(b for b in at.button if b.key=='replay_btn_step1').click().run()
    assert not at.exception
    sim=at.session_state['replay_sim']
    assert len(sim.trade_history)==1 and sim.trade_history[0]['action']=='BUY'
    for chart in at.get('plotly_chart'):
        assert all('ML Signal' not in trace.get('name','') for trace in json.loads(chart.proto.spec)['data'])
    # Exercise the final-scorecard rendering branch, not a full trading-performance run.
    replay_source=source.replay_window(at.session_state['replay_config_sig'][0],at.session_state['replay_config_sig'][1])
    sym,start,_=at.session_state['replay_config_sig']
    last=len(replay_source)-1
    at.session_state['replay_t']=last
    at.run()
    assert not at.exception and any('Replay Complete' in m.value for m in at.markdown)
    scorecard=next(d.value for d in at.dataframe if 'Participant' in d.value.columns)
    assert set(scorecard.Participant)=={'Player (You)'}
    assert any('Benchmark performance unavailable' in m.value for m in at.info)
    at.sidebar.radio[0].set_value(options[4]).run()
    next(n for n in at.selectbox if n.label=='Select exact instrument for preparation:').select_index(keys.index(selected)).run()
    assert not at.exception and any(NO_MODEL_REASON in m.value for m in at.info)
    assert set(at.dataframe[0].value.Strategy)=={'manual','history','buy_and_hold','persistence','sma','rsi','ml','fixed_blend'}
    assert any('preparation' in m.value.lower() for m in at.info)
    for chart in at.get('plotly_chart'):
        assert all('ML Signal' not in trace.get('name','') for trace in json.loads(chart.proto.spec)['data'])
    loader.assert_not_called()
