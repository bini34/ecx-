"""B01 policy equivalence and explicitly approved rounded-ledger migration."""
import ast
import copy
from decimal import Decimal,localcontext
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import subprocess
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.simulation.trading_engine import ECXTradingSimulator
from src.simulation.execution import step_ml_signal,run_ml_execution,completed_round_trips
from scripts import fee_hurdle_experiment as hurdle,lubpaa4_per_trade_analysis as per_trade

ROOT=Path(__file__).resolve().parents[1]


@lru_cache(None)
def legacy_source(path):
    return ast.parse(subprocess.check_output(['git','show','812f77a:'+path],cwd=ROOT,text=True))


def legacy_function(path,name,predictor):
    tree=legacy_source(path)
    names={'INITIAL_CAPITAL','MIN_HOLD_BARS','DEFAULT_START_DATE','THRESHOLDS','FER_PER_TON','FEE_RATE','ML_THRESHOLD'}
    constants=[n for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in names]
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    ns=dict(pd=pd,np=np,ECXTradingSimulator=ECXTradingSimulator,get_ml_predictions_for_symbol=predictor)
    exec(compile(ast.Module(body=constants+[function],type_ignores=[]),'<trusted P01 synthetic reference>','exec'),ns)
    return ns[name]


def fixture(prices=None):
    if prices is None:prices=3000.123456+13.731234*np.arange(35)
    d=pd.DataFrame(dict(trade_date=pd.date_range('2023-01-01',periods=len(prices)),symbol='FIXTURE',closing_price_birr=prices))
    directions=np.array(([.02]*7+[-.02]*7)*3)[:len(d)]
    predicted=pd.Series(d.closing_price_birr*(1+directions),index=d.index)
    return d,Mock(return_value=predicted)


def test_shared_execution_matches_original_hurdle_results_exactly(monkeypatch):
    from t03_support import source_for_prices,signal_service,reference_ml
    data,predict=fixture()
    historical=legacy_function('scripts/fee_hurdle_experiment.py','run_hurdle_sweep',predict)(data,'FIXTURE',start_date='')
    source=source_for_prices(data.closing_price_birr);service=signal_service(source)
    current=hurdle.run_hurdle_sweep(source,'FIXTURE',start_date='2023-01-01',inference_service=service,model_id='ridge')
    assert len(current)==len(historical)==len(hurdle.THRESHOLDS)==9
    for row,threshold in zip(current,hurdle.THRESHOLDS):
        reference,key=reference_ml(source,service,threshold)
        final=reference.get_portfolio_valuation({key:float(data.closing_price_birr.iloc[-1])})
        assert row['return_pct']==round((final-reference.initial_cash)/reference.initial_cash*100,2)
        assert row['trades']==len(reference.trade_history)
        assert row['fees_etb']==round(reference.total_fees_paid,2)
        assert row['final_etb']==round(final,2)
        assert row['benchmark_status']['status']=='unavailable'



@pytest.mark.parametrize('prices',[None,np.full(35,5000.),8750.12789+((-1.)**np.arange(35))*11.297001*np.arange(35)])
def test_approved_per_trade_report_uses_actual_simulator_ledger(monkeypatch,prices):
    from t03_support import source_for_prices,signal_service,reference_ml
    import src.simulation.trading_engine as engine
    data,predict=fixture(prices)
    historical=legacy_function('scripts/lubpaa4_per_trade_analysis.py','run_per_trade_analysis',predict)(data,'FIXTURE',start_date='')
    assert len(historical)==2
    source=source_for_prices(data.closing_price_birr);service=signal_service(source)
    recorded=[];run=engine.backtest_strategies
    def track(*args,**kwargs):
        result=run(*args,**kwargs);recorded.append(result);return result
    monkeypatch.setattr(engine,'backtest_strategies',track)
    result=per_trade.run_per_trade_analysis(source,'FIXTURE',start_date='2023-01-01',inference_service=service,model_id='ridge')
    assert len(recorded)==1
    reference,key=reference_ml(source,service)
    actual=recorded[0]['accounts']['ml']
    assert actual.trade_history==reference.trade_history
    assert actual.positions==reference.positions and actual.cash==reference.cash
    assert result==completed_round_trips(actual.trade_history,key,start_date='2023-01-01')
    assert sum(row['action']=='SELL' for row in actual.trade_history)==len(result)
    for i,trip in enumerate(result):
        buy,sell=actual.trade_history[2*i:2*i+2]
        assert trip['volume_ton']==buy['volume_ton']==sell['volume_ton']
        assert trip['buy_price']==buy['price_feresula'] and trip['sell_price']==sell['price_feresula']
        gross=Fraction(sell['accounting']['gross'])-Fraction(buy['accounting']['gross'])
        fees=Fraction(buy['accounting']['fee'])+Fraction(sell['accounting']['fee'])
        assert trip['gross_pnl']==float(gross) and trip['total_fee']==float(fees)
        assert trip['net_pnl']==float(gross-fees)==sell['realized_pnl']==float(Fraction(trip['exact_net_pnl']))
        assert pd.Timestamp(trip['buy_date'])==pd.Timestamp(buy['date'])
        assert pd.Timestamp(trip['sell_date'])==pd.Timestamp(sell['date'])
    assert len(actual.trade_history)==2*len(result)+int(bool(actual.trade_history) and actual.trade_history[-1]['action']=='BUY')
    for event in recorded[0]['execution_events']:
        if event['strategy']!='ml' or 'order' not in event:continue
        order=event['order']
        if order['side']=='BUY':
            expected=(order['cash_at_decision']/(1+order['fee_rate_at_decision'])/order['decision_price'])/(1000./17.)
            assert order['quantity']==expected
        if event['status']=='REJECTED':assert event['code']=='insufficient_cash'



def test_engine_helper_preserves_old_policy_with_explicit_sizing_epsilon():
    data,predict=fixture();prices=data.closing_price_birr.to_numpy();dates=data.trade_date.to_numpy()
    returns=(predict.return_value-data.closing_price_birr)/data.closing_price_birr
    for epsilon in [0.,1e-9]:
        reference=ECXTradingSimulator();candidate=ECXTradingSimulator();previous=0;held=0
        for i in range(len(prices)-1):
            position=reference.positions.get('FIXTURE',{}).get('volume_ton',0.)
            if position>0:held+=1
            if returns.iloc[i]>.01 and previous<=0 and position==0:
                volume=(reference.cash/(1+reference.transaction_fee_pct)/(prices[i]+epsilon))/reference.TON_TO_FERESULA
                if volume>=.1:
                    reference.buy(dates[i+1],'FIXTURE',volume,prices[i+1]);previous=1;held=0
            elif returns.iloc[i]<-.01 and previous>=0 and position>0 and held>=5:
                reference.sell(dates[i+1],'FIXTURE',position,prices[i+1]);previous=-1;held=0
        run_ml_execution(candidate,'FIXTURE',prices,dates,returns.to_numpy(),sizing_epsilon=epsilon)
        assert candidate.trade_history==reference.trade_history
        assert candidate.positions==reference.positions and candidate.cash==reference.cash


def test_ledger_report_never_mutates_or_invents_transactions():
    sim=ECXTradingSimulator();sim.buy('2023-01-01','FIXTURE',1,5000)
    original=copy.deepcopy(sim.trade_history)
    assert completed_round_trips(sim.trade_history,'FIXTURE')==[]
    assert sim.trade_history==original
    assert completed_round_trips(sim.trade_history,'MISSING')==[]
    sim.sell('2023-01-02','FIXTURE',.5,5100)
    # T02 supports partial cost allocation; an unclosed cycle is still omitted.
    before=copy.deepcopy(sim.trade_history)
    assert completed_round_trips(sim.trade_history,'FIXTURE')==[]
    assert sim.trade_history==before
    sim.sell('2023-01-03','FIXTURE',.5,5200)
    assert len(completed_round_trips(sim.trade_history,'FIXTURE'))==1
