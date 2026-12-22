"""T03 synthetic execution validation; real ECX strategy runs remain T06.

Signals receive only causal snapshots. Frozen orders and subsequent execution
outcomes are separate records. Accounts exclusively use T01/T02.
"""
from dataclasses import asdict
import numpy as np
import pandas as pd

from src.config import INITIAL_CAPITAL,ML_THRESHOLD,MIN_HOLD_BARS
from src.models.prediction_availability import PredictionUnavailable,NO_MODEL_REASON
from src.simulation.validation import number,TradingValidationError
from src.simulation.backtest_data import require_source,BacktestDataError
from src.simulation.execution import freeze_order,execute_frozen_order
from src.simulation.performance import capture_nav,performance_report,display_metrics,compare_performance

EQUITY_COLUMNS=['date','Buy_and_Hold','SMA_Crossover','RSI_Strategy','ML_Signal_Strategy']


def unavailable_result(code,reason,start_date=None,rows=0):
    return dict(status='unavailable',code=code,reason=reason,ml_status=PredictionUnavailable(code,reason).result(),
        benchmark_status=dict(status='unavailable',code=code,reason=reason),equity_df=pd.DataFrame(columns=EQUITY_COLUMNS),
        stats={},ml_trades=None,sma_trades=None,rsi_trades=None,start_date=start_date,window_rows=rows)


def backtest(source=None,selection='LWSD2',*,initial_capital=INITIAL_CAPITAL,ml_threshold=ML_THRESHOLD,
             start_date='2025-01-01',end_date=None,inference_service=None,model_id=None,execute=False,sizing_epsilon=1e-9):
    capital=number(initial_capital,'initial_capital',minimum=0)
    threshold=number(ml_threshold,'threshold',minimum=0)
    try:
        source=require_source(source);key=source.resolve(selection)
        rows=source.observations(key,start_date,end_date)
        if rows.empty:return unavailable_result('insufficient_observations','No observations in the selected instrument/window.',start_date,len(rows))
    except BacktestDataError as exc:return unavailable_result(exc.code,str(exc),start_date)
    if not execute:
        return dict(unavailable_result('preparation_only','Data preparation checked. Running the strategies on real data is not enabled in the dashboard.',start_date,len(rows)),
            status='prepared',instrument_id=key,preparation=source.preparation(key,start_date,end_date))
    if source.namespace!='synthetic':
        return unavailable_result('real_strategy_runs_deferred','Running the strategies on real ECX data is not enabled in the dashboard.',start_date,len(rows))
    from src.simulation.trading_engine import ECXTradingSimulator,get_strategy_stats
    accounts={name:ECXTradingSimulator(initial_cash=capital,allowed_symbols={key}) for name in ['buy_and_hold','sma','rsi','ml']}
    histories={name:[capture_nav(sim,rows.trade_date.iloc[0],phase='initial')] for name,sim in accounts.items()}
    previous={name:0 for name in ['sma','rsi','ml']};held_bars=0
    decisions=[];events=[];equity=[];model_status=PredictionUnavailable('no_compatible_model',NO_MODEL_REASON).result()
    benchmark_status=dict(status='unavailable',code='not_submitted',reason='No benchmark order was submitted.')
    metrics_unavailable={}
    column_for={'buy_and_hold':'Buy_and_Hold','sma':'SMA_Crossover','rsi':'RSI_Strategy','ml':'ML_Signal_Strategy'}
    # An observed initial capital point, not a fabricated price/trading date.
    equity.append(dict(date=rows.trade_date.iloc[0],**{c:capital for c in column_for.values()}))
    for index,row in enumerate(rows.itertuples()):
        snap=source.snapshot(row.observation_id,service=inference_service,model_id=model_id)
        record=asdict(snap)
        # Keep input preparation and execution/evaluation audit separate.
        decisions.append(record)
        if snap.prediction['status']=='available':model_status=snap.prediction
        elif model_status['status']!='available':model_status=snap.prediction
        if accounts['ml'].positions.get(key,{}).get('volume_ton',0)>0:held_bars+=1
        for strategy in ['buy_and_hold','sma','rsi','ml']:
            sim=accounts[strategy];position=sim.positions.get(key,{}).get('volume_ton',0.)
            action=None;quantity=None
            if strategy=='buy_and_hold':
                if index!=0:continue
                if not snap.eligibility['buy_and_hold']['eligible']:
                    benchmark_status=dict(status='unavailable',code='missing_decision_price',reason='Benchmark first decision price is unknown.')
                    events.append(dict(strategy=strategy,decision_observation_id=snap.observation_id,**benchmark_status));continue
                action='BUY';quantity=50.
            elif strategy in ('sma','rsi'):
                if not snap.eligibility[strategy]['eligible']:continue
                if strategy=='sma':
                    buying=snap.indicators['sma_7']>snap.indicators['sma_21'];selling=snap.indicators['sma_7']<snap.indicators['sma_21']
                else:buying=snap.indicators['rsi']<35;selling=snap.indicators['rsi']>65
                if buying and previous[strategy]<=0 and position==0:action='BUY'
                elif selling and previous[strategy]>=0 and position>0:action='SELL'
            else:
                if snap.prediction['status']!='available':continue
                predicted_return=snap.prediction['pred_return']
                if predicted_return>threshold and previous['ml']<=0 and position==0:action='BUY'
                elif predicted_return < -threshold and previous['ml']>=0 and position>0 and held_bars>=MIN_HOLD_BARS:action='SELL'
            if action is None:continue
            try:
                order=freeze_order(sim,key,snap.observation_id,snap.observation_date,snap.current_price,action,
                    quantity=quantity,sizing_epsilon=sizing_epsilon)
                outcome=execute_frozen_order(sim,order,source,end_date=end_date)
            except TradingValidationError as exc:
                outcome=dict(status='REJECTED',code=exc.code,reason=str(exc))
            events.append(dict(strategy=strategy,decision_observation_id=snap.observation_id,**outcome))
            if strategy=='buy_and_hold':
                benchmark_status=(dict(status='executed',code=None,reason=None,execution_date=outcome['execution_date'])
                    if outcome['status']=='EXECUTED' else dict(status='unavailable',code=outcome.get('code'),reason=outcome.get('reason')))
            else:
                # Preserve existing observed-regime behavior, not an execution
                # counter; no rejected order is automatically carried forward.
                if 'order' in outcome:previous[strategy]=1 if action=='BUY' else -1
                if strategy=='ml' and 'order' in outcome:held_bars=0
        if index+1<len(rows):
            next_row=rows.iloc[index+1];known=pd.notna(next_row.closing_price_birr)
            point=dict(date=next_row.trade_date)
            for strategy,sim in accounts.items():
                nav=capture_nav(sim,next_row.trade_date,
                    {key:float(next_row.closing_price_birr)} if known else {},unknown=() if known else {key})
                histories[strategy].append(nav)
                point[column_for[strategy]]=nav['equity']
            equity.append(point)
    eq=pd.DataFrame(equity,columns=EQUITY_COLUMNS)
    if benchmark_status['status']!='executed':eq['Buy_and_Hold']=np.nan
    if model_status['status']!='available':eq['ML_Signal_Strategy']=np.nan
    family_label={'ridge':'Ridge','random_forest':'Random Forest','xgboost':'XGBoost','fixed_blend':'Fixed Blend'}.get(
        getattr(inference_service,'family',None),'Selected Model')
    names={'buy_and_hold':'Buy & Hold Benchmark','sma':'SMA Crossover (7/21)','rsi':'RSI Mean Reversion','ml':f'ML Signal Strategy ({family_label})'}
    stats={};reports={}
    for strategy,name in names.items():
        if strategy=='buy_and_hold' and benchmark_status['status']!='executed':continue
        if strategy=='ml' and model_status['status']!='available':continue
        sim=accounts[strategy]
        context=dict(initial_capital=capital,instrument_id=key,
            start=rows.trade_date.iloc[0].isoformat(),end=rows.trade_date.iloc[-1].isoformat(),
            observation_dates=[date.isoformat() for date in rows.trade_date],
            valuation_convention='T02_exact_reference_current_observed_mark',fee_rate=sim.transaction_fee_pct,
            return_definition='terminal_equity_over_initial_minus_one_no_external_flows',
            execution_status=benchmark_status['status'] if strategy=='buy_and_hold' else 'strategy')
        reports[name]=performance_report(histories[strategy],capital,ledger=sim.trade_history,total_fees=sim._fees_exact,
            outcomes=[event for event in events if event['strategy']==strategy],context=context)
        stats[name]=display_metrics(reports[name])
        if reports[name]['unavailable']:metrics_unavailable[name]=reports[name]['unavailable']
    benchmark=reports.get('Buy & Hold Benchmark')
    comparisons={name:(compare_performance(report,benchmark) if benchmark is not None else
        dict(status='unavailable',reason='benchmark_not_executed',return_difference_pp=None,
             net_profit_difference_etb=None,relative_terminal_wealth=None))
        for name,report in reports.items() if name!='Buy & Hold Benchmark'}
    return dict(status='completed' if model_status['status']=='available' else 'partial',ml_status=model_status,
        benchmark_status=benchmark_status,instrument_id=key,dataset_version=source.dataset_version,
        equity_df=eq,stats=stats,metrics_unavailable=metrics_unavailable,performance_reports=reports,
        portfolio_history=histories,benchmark_comparisons=comparisons,
        ml_trades=len(accounts['ml'].trade_history) if model_status['status']=='available' else None,
        sma_trades=len(accounts['sma'].trade_history),rsi_trades=len(accounts['rsi'].trade_history),
        start_date=start_date,window_rows=len(rows),accounts=accounts,decision_records=decisions,execution_events=events)
