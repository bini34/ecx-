"""T03 causal decisions, frozen orders and trusted synthetic inference only."""
import copy
from datetime import timedelta
from dataclasses import asdict,replace
from decimal import Decimal,localcontext
from fractions import Fraction
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.data_preprocessing import build_daily_observations
from src.feature_engineering import engineer_features
from src.target_preparation import build_targets,MODEL_INPUT_COLUMNS
from src.models.artifacts import ArtifactStore,synthetic_dataset_contract
from src.models.temporal_validation import make_model_pipeline
from src.models.inference import InferenceService,FixedBlendService,FIXED_BLEND_ID,FIXED_BLEND_VERSION
from src.contracts import ArtifactReference,DatasetReference
from src.simulation.backtest_data import BacktestSource,BacktestDataError,canonical_instrument,export_preparation
from src.simulation.execution import freeze_order,execute_frozen_order
from src.simulation.trading_engine import ECXTradingSimulator,backtest_strategies
from src.simulation.trading_engine import step_replay_bar,compute_ridge_signal_up_to_t

ROOT=Path(__file__).resolve().parents[1]


def daily_fixture(n=85,*,warehouses=('W1',),years=(2013,),prices=None,missing=(),dates=None):
    dates=pd.date_range('2022-01-01',periods=n,freq='3D') if dates is None else pd.to_datetime(dates)
    records=[]
    for j,w in enumerate(warehouses):
        for year in years:
            for i,date in enumerate(dates):
                p=3000.+2*i+30*np.sin(i/4)+j*100 if prices is None else prices[i]
                records.append({'Trade Date':date,'Commodity Name':'Coffee','Description':'Local Washed Sidama 2',
                    'Symbol':'LWSD2','Closing Price Birr per feresula':np.nan if i in missing else p,
                    'Trade Volume in Ton':1.+i%4,'Warehouse':w,'Production Year':year})
    return build_daily_observations(pd.DataFrame(records),source_sha256='a'*64)[0]


@pytest.fixture(scope='module')
def synthetic_case(tmp_path_factory):
    daily=daily_fixture();features=engineer_features(daily);labels=build_targets(features)
    contract=synthetic_dataset_contract(labels)
    source=BacktestSource.synthetic_validation(daily,dataset_contract=contract)
    train=labels.loc[labels.feature_target_eligible].iloc[:20].copy()
    cutoff=(pd.Timestamp(train.target_observation_date.max()).to_pydatetime()+timedelta(days=1)).date().isoformat()
    root=tmp_path_factory.mktemp('T03 trusted synthetic')
    services={}
    for family in ['ridge','random_forest','xgboost']:
        parameters={'alpha':1.} if family=='ridge' else {'n_estimators':3,'max_depth':2}
        pipeline=make_model_pipeline(family,parameters)
        target=train.target_price_t_plus_1 if family=='ridge' else train.target_price_ratio
        pipeline.fit(train,target) # Tiny generated data only, never real ECX fitting.
        store=ArtifactStore(root/family,'synthetic')
        trust=store.publish(version=family+'-t03',pipeline=pipeline,family=family,dataset=contract,
            training_frame=train,cutoff=cutoff,source_git_commit='e18e2e3061a8cc6d688440802a3ec1d64ae5dd50',
            training_code_files=['tests/test_backtest_preparation.py'],metrics=dict(scope='synthetic_validation'),
            provenance='T03 generated causal fixture; not ECX data, accuracy or trading results')
        reference=ArtifactReference(root/family,trust.version,'synthetic',trust)
        dataset=DatasetReference(root/'source','synthetic',contract['dataset_version'],contract['schema_version'])
        service=InferenceService.synthetic_validation(family,family,reference,dataset,dataset_contract=contract,store=store)
        assert service.error is None
        services[family]=service
    return daily,source,services,contract


@pytest.mark.parametrize('future_price',[4800.,5000.,5200.])
def test_frozen_quantity_independent_of_future_price_and_exact_affordability(future_price):
    data=daily_fixture(n=3,prices=[5000.,future_price,1000.])
    source=BacktestSource.synthetic_validation(data);key=source.resolve('LWSD2');row=source.observations(key).iloc[0]
    sim=ECXTradingSimulator(allowed_symbols={key});before=copy.deepcopy(vars(sim))
    order=freeze_order(sim,key,row.observation_id,row.trade_date,5000.,'BUY',sizing_epsilon=1e-9)
    assert vars(sim)==before
    assert order.quantity==(1e6/1.002/(5000.+1e-9))/(1000./17.)
    outcome=execute_frozen_order(sim,order,source)
    with localcontext() as ctx:
        ctx.prec=2000
        exact=(Decimal.from_float(order.quantity)*Decimal.from_float(1000./17.)*
            Decimal.from_float(future_price)*(1+Decimal.from_float(.002)))
        if future_price>5000.:
            assert exact>Decimal(1000000) and outcome['code']=='insufficient_cash' and vars(sim)==before
        else:
            assert exact<Decimal(1000000) and outcome['status']=='EXECUTED'
            assert sim.positions[key]['volume_ton']==order.quantity
            assert sim._cash_exact==Fraction(1000000)-Fraction(exact)
            if future_price<5000.:assert sim.cash>39000
    with pytest.raises(Exception):order.quantity=99


@pytest.mark.parametrize('n,missing,code',[(1,(),'no_observed_successor'),(3,(1,),'missing_execution_price')])
def test_absent_or_unknown_immediate_execution_never_carries_to_later_price(n,missing,code):
    source=BacktestSource.synthetic_validation(daily_fixture(n=n,missing=missing))
    key=source.resolve('LWSD2');row=source.observations(key).iloc[0];sim=ECXTradingSimulator(allowed_symbols={key})
    order=freeze_order(sim,key,row.observation_id,row.trade_date,row.closing_price_birr,'BUY',quantity=.1)
    before=copy.deepcopy(vars(sim));out=execute_frozen_order(sim,order,source)
    assert out['status']=='unavailable' and out['code']==code and vars(sim)==before
    assert not sim.trade_history


def test_irregular_gap_is_actual_next_event_without_date_fabrication():
    source=BacktestSource.synthetic_validation(daily_fixture(n=3,dates=['2022-01-01','2023-08-14','2024-11-01']))
    key=source.resolve('LWSD2');rows=source.observations(key);sim=ECXTradingSimulator(allowed_symbols={key})
    order=freeze_order(sim,key,rows.iloc[0].observation_id,rows.iloc[0].trade_date,rows.iloc[0].closing_price_birr,'BUY',quantity=.1)
    out=execute_frozen_order(sim,order,source)
    assert out['status']=='EXECUTED' and out['execution_date']=='2023-08-14'
    assert source.observations(key).trade_date.tolist()==pd.to_datetime(['2022-01-01','2023-08-14','2024-11-01']).tolist()


@pytest.mark.parametrize('ambiguity',['warehouse','production_year'])
def test_ambiguous_symbol_requires_explicit_approved_identity(ambiguity):
    daily=daily_fixture(n=4,warehouses=('W1','W2') if ambiguity=='warehouse' else ('W1',),years=(2013,2014) if ambiguity=='production_year' else (2013,))
    source=BacktestSource.synthetic_validation(daily)
    with pytest.raises(BacktestDataError,match='multiple'):source.resolve('LWSD2')
    for row in source.instruments().itertuples():
        selected=source.observations((row.symbol,row.warehouse,row.production_year))
        assert selected.instrument_id.eq(row.instrument_id).all() and len(selected)==4
    with pytest.raises(BacktestDataError,match='No observations'):source.resolve(('LWSD2','MISSING',2013))


@pytest.mark.parametrize('mutation',['instrument','date','price','side','oversell'])
def test_forged_or_invalid_order_preserves_complete_financial_state(mutation):
    source=BacktestSource.synthetic_validation(daily_fixture(n=4,warehouses=('W1','W2')))
    key=source.instruments().instrument_id.iloc[0];row=source.observations(key).iloc[0]
    sim=ECXTradingSimulator(allowed_symbols=set(source.instruments().instrument_id))
    order=freeze_order(sim,key,row.observation_id,row.trade_date,row.closing_price_birr,'BUY',quantity=.1)
    if mutation=='instrument':order=replace(order,instrument_id=source.instruments().instrument_id.iloc[1])
    elif mutation=='date':order=replace(order,decision_date='2021-01-01')
    elif mutation=='price':order=replace(order,decision_price=1.)
    elif mutation=='side':order=replace(order,side='HOLD')
    else:order=replace(order,side='SELL',quantity=np.nextafter(.1,np.inf))
    before=copy.deepcopy(vars(sim));out=execute_frozen_order(sim,order,source)
    assert out['status']=='REJECTED' and vars(sim)==before


@pytest.mark.parametrize('price,missing,code',[(5000.,(), 'insufficient_cash'),(10.,(1,),'missing_execution_price'),(10.,(),None)])
def test_primary_benchmark_is_frozen_50_tons_and_fills_only_after_first_decision(price,missing,code):
    source=BacktestSource.synthetic_validation(daily_fixture(n=25,prices=[price]*25,missing=missing))
    result=backtest_strategies(source,'LWSD2',start_date='',execute=True)
    event=next(e for e in result['execution_events'] if e['strategy']=='buy_and_hold')
    assert event['order']['quantity']==50 and event['order']['decision_date']=='2022-01-01'
    if code:
        assert event['code']==code and result['benchmark_status']['status']=='unavailable'
        assert 'Buy & Hold Benchmark' not in result['stats'] and result['equity_df'].Buy_and_Hold.isna().all()
        assert not result['accounts']['buy_and_hold'].trade_history
    else:
        assert result['benchmark_status']['status']=='executed'
        assert event['execution_date']=='2022-01-04'
        assert result['accounts']['buy_and_hold'].trade_history[0]['volume_ton']==50
        assert result['equity_df'].iloc[0].Buy_and_Hold==1e6
        assert result['equity_df'].iloc[0].date==pd.Timestamp('2022-01-01')


def test_non_ml_eligibility_does_not_depend_on_ML_warmup_or_future_labels():
    source=BacktestSource.synthetic_validation(daily_fixture(n=35))
    key=source.resolve('LWSD2');rows=source.observations(key)
    first=source.snapshot(rows.iloc[0].observation_id)
    assert first.eligibility['manual']['eligible'] and first.eligibility['persistence']['eligible']
    assert not first.eligibility['ml']['eligible']
    assert source.snapshot(rows.iloc[21].observation_id).eligibility['sma']['eligible']
    final=source.snapshot(rows.iloc[-1].observation_id)
    assert final.feature_eligible and final.eligibility['ml']['eligible']
    assert source.execution_after(final.observation_id,key)['code']=='no_observed_successor'
    view=asdict(final)
    assert not any(k.startswith('target_') for k in view) and list(final.features)==list(MODEL_INPUT_COLUMNS)
    assert not any(k.startswith('target_') for k in final.features)


@pytest.mark.parametrize('change',['append','remove','price','volume','other_instrument_price','other_instrument_volume','future_targets'])
def test_available_positive_inference_and_decision_prefix_invariance(synthetic_case,change):
    daily,original,services,contract=synthetic_case
    service=services['ridge'];rows=original.observations('LWSD2');row=rows.iloc[60];date=row.trade_date
    before=original.snapshot(row.observation_id,service=service,model_id='ridge')
    assert before.prediction['status']=='available' and before.prediction['pred_price']>0
    changed=daily.copy()
    if change=='remove':changed=changed.loc[changed.trade_date.le(date)]
    elif change=='append':
        extra=daily.iloc[[-1]].copy();extra['trade_date']=pd.to_datetime([pd.Timestamp(extra.trade_date.iloc[0]).to_pydatetime()+timedelta(days=100)])
        extra['observation_id']=[json.dumps([d.date().isoformat(),'LWSD2','W1',2013],separators=(',',':')) for d in extra.trade_date]
        extra['source_record_ids']='["synthetic-appended"]';extra['source_count']=1
        changed=pd.concat([changed,extra],ignore_index=True)
    elif change=='future_targets':changed['target_price_t_plus_1']=1e30;changed['target_observation_date']='2099-01-01'
    elif change.startswith('other_'):
        extra=daily.copy();extra['warehouse']='W2'
        extra['instrument_id']=canonical_instrument('LWSD2','W2',2013)
        extra['source_record_ids']=[json.dumps(['other-fixture-'+str(i)]) for i in range(len(extra))]
        extra['observation_id']=[json.dumps([d.date().isoformat(),'LWSD2','W2',2013],separators=(',',':')) for d in extra.trade_date]
        # Adding an instrument changes known market context, so compare two
        # matched sources before/after only its FUTURE values are changed.
        combined=pd.concat([daily,extra]).sort_values('trade_date',kind='stable').reset_index(drop=True)
        baseline=BacktestSource.synthetic_validation(combined,dataset_contract=contract)
        before=baseline.snapshot(row.observation_id,service=service,model_id='ridge')
        changed=combined.copy();mask=changed.warehouse.eq('W2')&changed.trade_date.gt(date)
        changed.loc[mask,'closing_price_birr' if change.endswith('price') else 'volume_ton']*=9
    else:changed.loc[changed.trade_date.gt(date),'closing_price_birr' if change=='price' else 'volume_ton']*=9
    candidate=BacktestSource.synthetic_validation(changed,dataset_contract=contract)
    after=candidate.snapshot(row.observation_id,service=service,model_id='ridge')
    assert asdict(before)==asdict(after)
    assert after.prediction['status']=='available'


@pytest.mark.parametrize('family',['ridge','random_forest','xgboost','fixed_blend'])
def test_trusted_complete_pipeline_inference_provenance_and_no_refit(synthetic_case,monkeypatch,family):
    _,source,services,_=synthetic_case
    service=FixedBlendService(FIXED_BLEND_ID,FIXED_BLEND_VERSION,services) if family=='fixed_blend' else services[family]
    model_id=service.model_id;row=source.observations('LWSD2').iloc[60]
    for s in services.values():monkeypatch.setattr(s.loaded.pipeline,'fit',Mock(side_effect=AssertionError('No refit')))
    snap=source.snapshot(row.observation_id,service=service,model_id=model_id)
    assert snap.prediction['status']=='available' and snap.prediction['model_version']
    assert snap.prediction['instrument_id']==row.instrument_id and snap.prediction['observation_id']==row.observation_id
    if family=='fixed_blend':assert len(snap.prediction['component_predictions'])==3
    else:assert snap.prediction['provenance']['manifest_sha256']==service.reference.trust.manifest_sha256


def test_model_trained_on_future_information_cannot_predict_historical_decisions(synthetic_case):
    _,source,services,_=synthetic_case
    row=source.observations('LWSD2').iloc[35]
    result=source.snapshot(row.observation_id,service=services['ridge'],model_id='ridge').prediction
    assert result['status']=='unavailable' and result['code']=='model_not_yet_trained'
    assert result['signal'] is None and result['pred_price'] is None


@pytest.mark.parametrize('defect',['no_service','wrong_model','wrong_dataset','incomplete_blend'])
def test_unavailable_predictions_never_create_fallback_signals(synthetic_case,defect):
    daily,source,services,contract=synthetic_case;service=services['ridge'];model='ridge'
    if defect=='no_service':service=None
    elif defect=='wrong_model':model='different'
    elif defect=='wrong_dataset':source=BacktestSource.synthetic_validation(daily,dataset_contract=dict(contract,dataset_id='b'*64))
    else:service=FixedBlendService(FIXED_BLEND_ID,FIXED_BLEND_VERSION,{'ridge':service});model=FIXED_BLEND_ID
    row=source.observations('LWSD2').iloc[60];prediction=source.snapshot(row.observation_id,service=service,model_id=model).prediction
    assert prediction['status']=='unavailable' and prediction['pred_price'] is None and prediction['signal'] is None


@pytest.mark.parametrize('defect',['duplicate','unordered','bad_observation','bad_instrument','missing_lineage','numeric_date','infinite_price'])
def test_invalid_source_is_rejected_explicitly(defect):
    data=daily_fixture(n=5)
    if defect=='duplicate':data=pd.concat([data,data.iloc[[0]]],ignore_index=True).sort_values('trade_date')
    elif defect=='unordered':data=data.iloc[::-1]
    elif defect=='bad_observation':data.loc[0,'observation_id']='fake'
    elif defect=='bad_instrument':data.loc[0,'instrument_id']='fake'
    elif defect=='missing_lineage':data.loc[0,'source_record_ids']='[]'
    elif defect=='numeric_date':data['trade_date']=0
    else:data.loc[0,'closing_price_birr']=np.inf
    with pytest.raises((BacktestDataError,ValueError)):BacktestSource.synthetic_validation(data)


def test_approved_D06_preparation_integrity_counts_and_no_real_execution():
    source=BacktestSource.from_d06()
    assert len(source.verified_files)+1==28
    assert len(source._features)==14565 and len(source.instruments())==556
    assert source._features.feature_eligible.sum()==8655
    counts=source._evaluation
    assert counts.target_available.sum()==13958 and counts.feature_target_eligible.sum()==8544
    with pytest.raises(BacktestDataError,match='multiple'):source.resolve('LWSD2')
    key=source.instruments().instrument_id.iloc[0]
    result=backtest_strategies(source,instrument_id=key,start_date='',execute=True)
    # Refuse before creating any account/strategy results, including if that
    # instrument is too short; never silently run real ECX strategies in tests.
    assert result['status']=='unavailable' and result['equity_df'].empty and result['stats']=={}


def test_missing_D06_never_falls_back_to_legacy(tmp_path):
    with pytest.raises(BacktestDataError,match='D06'):BacktestSource.from_d06(tmp_path/'missing')


def test_benchmark_with_no_successor_is_explicitly_unavailable():
    source=BacktestSource.synthetic_validation(daily_fixture(n=1))
    result=backtest_strategies(source,'LWSD2',start_date='',execute=True)
    assert result['benchmark_status']['code']=='no_observed_successor'
    assert result['execution_events'][0]['order']['quantity']==50
    assert 'Buy & Hold Benchmark' not in result['stats']


def test_validated_missing_replay_event_consumes_unsuccessful_order_without_mutation_or_price_fill():
    source=BacktestSource.synthetic_validation(daily_fixture(n=4,missing=(1,)))
    key=source.resolve('LWSD2');window=source.replay_window(key)
    sim=ECXTradingSimulator(allowed_symbols={key});before=copy.deepcopy(vars(sim))
    order=dict(id=1,submitted_t=0,symbol=key,side='BUY',volume_ton=.1,status='PENDING',order_type='MARKET')
    history=[];markers=[]
    result=step_replay_bar(window,sim,[order],{},history,markers,0,key)
    assert result['next_t']==1 and result['pending_orders']==[]
    assert result['events'][0]['code']=='missing_execution_price' and vars(sim)==before
    assert history[0]['phase']=='initial' and history[0]['equity']==sim.initial_cash
    assert history[-1]['price'] is None and markers==[]  # T04 retains pre-transaction NAV.
    later=step_replay_bar(window,sim,result['pending_orders'],{},history,markers,1,key)
    assert later['next_t']==2 and sim.trade_history==[] and vars(sim)==before


def test_synthetic_execution_accounts_reconcile_with_T02(synthetic_case):
    _,source,services,_=synthetic_case
    result=backtest_strategies(source,'LWSD2',start_date='2022-06-01',execute=True,inference_service=services['ridge'],model_id='ridge')
    assert result['decision_records'] and result['execution_events']
    for sim in result['accounts'].values():
        view=sim.accounting_summary({source.resolve('LWSD2'):source.observations('LWSD2').closing_price_birr.iloc[-1]})
        assert Fraction(view['exact']['portfolio_equity'])-Fraction.from_float(sim.initial_cash)==Fraction(view['exact']['realized_pnl'])+Fraction(view['exact']['unrealized_pnl'])


def test_replay_uses_same_trusted_as_of_inference_and_exact_instrument(synthetic_case):
    _,source,services,_=synthetic_case
    key=source.resolve('LWSD2');window=source.replay_window(key);row=window.iloc[60]
    expected=source.snapshot(row.observation_id,service=services['ridge'],model_id='ridge').prediction
    result=compute_ridge_signal_up_to_t(window,60,inference_service=services['ridge'])
    assert result['status']=='available' and result['pred_price']==expected['pred_price']
    assert result['instrument_id']==key and result['observation_id']==row.observation_id
    assert result['provenance']==expected['provenance']
    future=window.copy();future.loc[61:,'closing_price_birr']*=7;future.loc[61:,'volume_ton']*=11
    assert compute_ridge_signal_up_to_t(future,60,inference_service=services['ridge'])==result
    future.attrs['namespace']='production'
    rejected=compute_ridge_signal_up_to_t(future,60,inference_service=services['ridge'])
    assert rejected['status']=='unavailable' and rejected['code']=='untrusted_model' and rejected['signal'] is None


@pytest.mark.parametrize('family,label',[('ridge','Ridge'),('random_forest','Random Forest'),('xgboost','XGBoost'),('fixed_blend','Fixed Blend')])
def test_synthetic_runner_reports_selected_model_identity_without_mislabelling(synthetic_case,family,label):
    _,source,services,_=synthetic_case
    service=FixedBlendService(FIXED_BLEND_ID,FIXED_BLEND_VERSION,services) if family=='fixed_blend' else services[family]
    result=backtest_strategies(source,'LWSD2',start_date='2022-06-01',execute=True,
        inference_service=service,model_id=service.model_id)
    assert result['ml_status']['status']=='available' and result['ml_status']['model_id']==service.model_id
    assert result['ml_status']['model_version']
    assert f'ML Signal Strategy ({label})' in result['stats']
    if family!='ridge':assert 'ML Signal Strategy (Ridge)' not in result['stats']


def test_strategy_specific_warmup_and_explicit_persistence_do_not_require_future_targets():
    source=BacktestSource.synthetic_validation(daily_fixture(n=40,missing=(2,)))
    rows=source.observations('LWSD2');first=source.snapshot(rows.observation_id.iloc[0])
    assert first.eligibility['manual']['eligible'] and first.eligibility['history']['eligible']
    assert not first.eligibility['ml']['eligible'] and not first.eligibility['sma']['eligible']
    baseline=source.persistence_forecast(rows.observation_id.iloc[0])
    assert baseline['status']=='available' and baseline['pred_price']==first.current_price and baseline['pred_return']==0
    assert first.prediction['status']=='unavailable' and first.prediction['signal'] is None
    unknown=source.snapshot(rows.observation_id.iloc[2])
    assert unknown.eligibility['history']['eligible'] and not unknown.eligibility['manual']['eligible']
    assert source.persistence_forecast(unknown.observation_id)['status']=='unavailable'
    last=source.snapshot(rows.observation_id.iloc[-1])
    assert last.feature_eligible and last.eligibility['ml']['eligible'] and not last.signal_eligibility['ml']['eligible']
    assert source.execution_after(last.observation_id,last.instrument_id)['code']=='no_observed_successor'
    # A missing price restarts full-window non-ML eligibility; no interpolation.
    assert not source.snapshot(rows.observation_id.iloc[22]).eligibility['sma']['eligible']
    assert source.snapshot(rows.observation_id.iloc[23]).eligibility['sma']['eligible']


def test_preparation_export_keeps_outcomes_separate_preserves_unknowns_and_is_immutable(tmp_path):
    source=BacktestSource.synthetic_validation(daily_fixture(n=4,missing=(1,)))
    destination=export_preparation(source,'LWSD2',tmp_path/'evidence')
    decisions=json.loads((destination/'decision_inputs.json').read_text())
    execution=json.loads((destination/'execution_opportunities.json').read_text())
    manifest=json.loads((destination/'manifest.json').read_text())
    assert len(decisions)==4 and decisions[1]['current_price'] is None
    assert all(len(x['feature_inputs'])==51 and not any(k.startswith('target_') for k in x) for x in decisions)
    assert all('execution_observation_id' not in x and 'execution_date' not in x for x in decisions)
    assert execution[0]['code']=='missing_execution_price' and execution[-1]['code']=='no_observed_successor'
    assert manifest['counts']['observations']==4 and manifest['counts']['execution_available']==2
    assert json.loads((destination/'evaluation_outcomes.json').read_text())==[]
    original={p.name:p.read_bytes() for p in destination.iterdir()}
    with pytest.raises(FileExistsError):export_preparation(source,'LWSD2',destination)
    assert {p.name:p.read_bytes() for p in destination.iterdir()}==original
    with pytest.raises(ValueError,match='protected'):export_preparation(source,'LWSD2',ROOT/'models'/'T03-forbidden')
