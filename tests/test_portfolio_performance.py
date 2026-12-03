"""T04 independent analytical/Decimal references; synthetic portfolios only."""
import copy
from datetime import datetime, timedelta
from decimal import Decimal, localcontext
from fractions import Fraction
import math

import numpy as np
import pandas as pd
import pytest

from src.simulation.performance import (
    performance_report, capture_nav, report_from_values, display_metrics,
    trade_statistics, compare_performance, round_trip_statistics, YEAR_SECONDS,
)
from src.simulation.trading_engine import ECXTradingSimulator, compute_equity_metrics, get_strategy_stats, step_replay_bar
from src.simulation.execution import completed_round_trips


def history(values, dates=None):
    if dates is None: dates=pd.date_range('2023-01-01',periods=len(values),freq='D')
    return [dict(date=d,equity=v) for d,v in zip(dates,values)]


@pytest.mark.parametrize('values,total,drawdown',[
    ([100,100,100],0,0),([100,110,121],.21,0),([100,90,81],-.19,.19),
    ([100,80,120,90,120,130,117],.17,.25),([100,80,70],-.3,.3),
    ([100,0],-1,1),([100],0,0),([100,90],-.1,.1),
])
def test_analytical_returns_and_observed_drawdowns(values,total,drawdown):
    report=performance_report(history(values),100)
    assert report['metrics']['total_return']==pytest.approx(total)
    assert report['metrics']['net_profit']==values[-1]-100
    assert report['metrics']['max_drawdown']==pytest.approx(drawdown)


def test_drawdown_chronology_recovery_ties_and_unrecovered_episode():
    result=performance_report(history([100,100,80,120,120,90,120,110]),100)
    assert result['metrics']['max_drawdown']==.25
    dd=result['drawdown']
    assert dd['peak_date'].startswith('2023-01-05')
    assert dd['trough_date'].startswith('2023-01-06')
    assert dd['recovery_date'].startswith('2023-01-07') and dd['recovered']
    assert dd['recovery_duration_days']==2
    open_result=performance_report(history([100,110,90]),100)['drawdown']
    assert open_result['recovery_date'] is None and open_result['recovered'] is False
    assert open_result['recovery_duration_days'] is None and open_result['elapsed_to_end_days']==1


@pytest.mark.parametrize('years,final,expected',[(1,110,.1),(1,90,-.1),(2,121,.1),(2,81,-.1),(1,0,-1)])
def test_compound_return_actual_elapsed_time_with_analytical_reference(years,final,expected):
    dates=[datetime(2023,1,1),datetime(2023,1,1)+timedelta(seconds=YEAR_SECONDS*years)]
    report=performance_report(history([100,final],dates),100)
    assert report['metrics']['annualized_return']==pytest.approx(expected,abs=2e-14)
    assert report['metrics']['elapsed_years']==years
    assert report['metrics']['sharpe_ratio'] is None  # one return


def test_short_period_overflow_not_capped_and_regular_short_result_disclosed():
    result=performance_report(history([100,101]),100)
    expected=math.expm1(math.log(1.01)*365.25)
    assert result['metrics']['annualized_return']==pytest.approx(expected)
    assert 'short_period_annualized_extrapolation' in result['warnings']
    huge=performance_report(history([1,1e308]),1)
    assert huge['metrics']['annualized_return'] is None
    assert huge['unavailable']['annualized_return']=='numerical_overflow'
    # No intermediate float-ratio overflow for a representable annualized result.
    dates=[datetime(2020,1,1),datetime(2020,1,1)+timedelta(seconds=2*YEAR_SECONDS)]
    large=performance_report(history([1e-200,1e200],dates),1e-200)
    assert math.isfinite(large['metrics']['annualized_return'])
    assert large['metrics']['total_return'] is None


def test_compound_return_preserves_small_exact_financial_gain():
    dates=[datetime(2023,1,1),datetime(2023,1,1)+timedelta(seconds=YEAR_SECONDS)]
    initial=Fraction(10**12);final=initial+Fraction(1,10000)
    result=performance_report(history([initial,final],dates),initial)
    assert result['metrics']['net_profit']==.0001
    assert result['metrics']['annualized_return']==pytest.approx(1e-16,rel=1e-14,abs=0)


def test_7_percent_risk_free_sample_variance_and_no_unconditional_252():
    dates=[datetime(2023,1,1)+timedelta(seconds=i*YEAR_SECONDS) for i in range(3)]
    report=performance_report(history([100,110,99],dates),100)
    with localcontext() as ctx:
        ctx.prec=80
        sigma=Decimal('.02').sqrt()
        expected=Decimal('-.07')/sigma
    assert report['metrics']['annualized_volatility']==pytest.approx(float(sigma),abs=1e-15)
    assert report['metrics']['sharpe_ratio']==pytest.approx(float(expected),abs=1e-14)
    assert report['metadata']['annual_risk_free']==.07
    assert report['metadata']['variance_ddof']==1
    zero_rf=performance_report(history([100,110,99],dates),100,annual_risk_free=0)
    assert zero_rf['metrics']['sharpe_ratio']==pytest.approx(0,abs=1e-15)


@pytest.mark.parametrize('values',[[100,100,100],[100,110,121],[100,90,81]])
def test_exact_constant_return_variance_is_zero_without_epsilon(values):
    report=performance_report(history(values),100)
    assert report['metrics']['annualized_volatility']==0
    assert report['metrics']['sharpe_ratio'] is None
    assert report['unavailable']['sharpe_ratio']=='zero_volatility'


def test_irregular_history_retained_but_risk_unavailable_without_resampling():
    values=[100,110,121,118]
    regular=performance_report(history(values),100)
    irregular=performance_report(history(values,['2023-01-01','2023-06-01','2024-12-31','2026-01-01']),100)
    assert irregular['metrics']['total_return']==regular['metrics']['total_return']
    assert irregular['metrics']['annualized_return']!=regular['metrics']['annualized_return']
    assert irregular['metrics']['max_drawdown']==regular['metrics']['max_drawdown']
    assert irregular['metrics']['sharpe_ratio'] is None and irregular['metrics']['annualized_volatility'] is None
    assert irregular['unavailable']['sharpe_ratio']=='irregular_intervals'
    assert irregular['metadata']['observations']==4


@pytest.mark.parametrize('values,capital,reason',[
    ([],100,'empty_history'),([0,0],0,'zero_initial_capital'),([100],100,'nonpositive_duration'),
])
def test_empty_zero_capital_and_zero_duration_are_explicit(values,capital,reason):
    report=performance_report(history(values),capital)
    assert report['metrics']['annualized_return'] is None
    assert report['unavailable']['annualized_return']==reason
    if capital==0:
        assert report['metrics']['net_profit']==0 and report['metrics']['total_return'] is None
        assert report['metrics']['max_drawdown'] is None
    if not values: assert report['metrics']['final_equity'] is None


def test_undated_duplicate_times_and_omitted_initial_nav_do_not_invent_dates():
    sim=ECXTradingSimulator(100)
    report=report_from_values(pd.Series([90.]),100,sim)
    assert report['metrics']['max_drawdown']==.1
    assert report['metadata']['initial_nav_inserted_undated']
    assert report['metrics']['annualized_return'] is None
    assert report['drawdown']['peak_date'] is None
    duplicate=performance_report(history([100,99,98],['2023-01-01']*3),100)
    assert duplicate['unavailable']['sharpe_ratio']=='nonpositive_interval'
    assert duplicate['unavailable']['annualized_return']=='nonpositive_duration'


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),float('-inf'),True,'100',-1])
def test_invalid_equity_rejected_not_forgiven(bad):
    with pytest.raises(ValueError): performance_report(history([100,bad]),100)


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),True,'100',-1])
def test_invalid_capital_rejected(bad):
    with pytest.raises(ValueError): performance_report(history([100]),bad)


@pytest.mark.parametrize('dates',[[0,1],['not-a-date','2023-01-02'],['2023-01-02','2023-01-01'],['2023-01-01','2023-01-02T00:00:00Z']])
def test_invalid_or_incompatible_dates_rejected(dates):
    with pytest.raises(ValueError): performance_report(history([100,101],dates),100)


def test_aware_elapsed_times_are_normalized_without_guessing_timezone():
    result=performance_report(history([100,101],['2023-01-01T03:00:00+03:00','2023-01-02T00:00:00Z']),100)
    assert result['metrics']['elapsed_years']==1/365.25


def test_missing_and_stale_valuations_are_not_zero_or_filled():
    points=history([100,None,110])
    report=performance_report(points,100)
    assert report['metrics']['total_return']==.1
    assert report['metrics']['max_drawdown'] is None and report['metrics']['sharpe_ratio'] is None
    assert report['metadata']['missing_valuations']==1
    missing_final=performance_report(history([100,100,None]),100)
    assert missing_final['metrics']['net_profit'] is None
    points=history([100,101,102]);points[1]['mark_status']='stale'
    stale=performance_report(points,100)
    assert stale['metrics']['max_drawdown'] is None


def test_dated_dataframe_preserves_explicit_unknown_snapshots_and_rejects_unmarked_nan():
    sim=ECXTradingSimulator(100_000,allowed_symbols={'A'})
    points=[capture_nav(sim,'2023-01-01',phase='initial')]
    sim.buy('2023-01-02','A',1.,100.)
    points.append(capture_nav(sim,'2023-01-02',unknown={'A'}))
    frame=pd.DataFrame(points)
    report=report_from_values(frame,sim.initial_cash,sim)
    assert report==report_from_values(points,sim.initial_cash,sim)
    assert report['metrics']['final_equity'] is None
    frame.loc[1,'mark_status']='observed'
    with pytest.raises(ValueError): report_from_values(frame,sim.initial_cash,sim)


def test_independent_decimal_fee_and_initial_nav_reconciliation_no_exit_fee():
    sim=ECXTradingSimulator(1_000_000,allowed_symbols={'A'})
    before=copy.deepcopy(vars(sim));initial=capture_nav(sim,'2025-01-01',phase='initial')
    assert vars(sim)==before
    assert sim.buy('2025-01-02','A',1.,5000.)['status']=='EXECUTED'
    marked=capture_nav(sim,'2025-01-02',{'A':5000.})
    report=report_from_values([initial,marked],sim.initial_cash,sim)
    with localcontext() as ctx:
        ctx.prec=200
        fee=Decimal.from_float(1000/17)*Decimal(5000)*Decimal.from_float(.002)
        expected=Decimal(1_000_000)-fee
        assert Decimal(Fraction(marked['exact_equity']).numerator)/Decimal(Fraction(marked['exact_equity']).denominator)==expected
        assert report['metrics']['net_profit']==float(-fee)
        assert report['metrics']['max_drawdown']==float(fee/Decimal(1_000_000))
    assert marked['unrealized_pnl']==-sim.total_fees_paid
    assert marked['realized_pnl']==0 and marked['cumulative_fees']==sim.total_fees_paid
    assert marked['holdings_value']>0 and marked['cash']>0
    unknown=capture_nav(sim,'2025-01-03',unknown={'A'})
    assert unknown['equity'] is None and unknown['cash']==sim.cash
    fallback=capture_nav(sim,'2025-01-03')
    assert fallback['mark_provenance']['A']['status']=='entry_quote_fallback'
    assert fallback['equity']==marked['equity']
    assert capture_nav(sim,'2025-01-03',{'A':5000.},mark_dates={'A':'2025-01-02'})['mark_status']=='stale'
    with pytest.raises(ValueError): capture_nav(sim,'2025-01-03',{'A':5000.},mark_dates={'A':'2025-01-04'})


def sale_account():
    sim=ECXTradingSimulator(1_000_000,transaction_fee_pct=0,allowed_symbols={'A'})
    outcomes=[sim.buy('2023-01-01','A',1.,100.),sim.sell('2023-01-02','A',.25,120.),
              sim.sell('2023-01-03','A',.25,80.),sim.sell('2023-01-04','A',.5,100.)]
    return sim,outcomes


def test_sale_event_denominator_break_even_and_complete_round_trip_distinction():
    sim,outcomes=sale_account()
    stats=trade_statistics(sim.trade_history,outcomes=outcomes,total_fees=sim._fees_exact)
    assert stats['transactions']==4 and stats['purchases']==1 and stats['sales']==3
    assert stats['profitable_sales']==stats['losing_sales']==stats['break_even_sales']==1
    assert stats['win_rate']==1/3 and stats['completed_round_trips']==1
    assert stats['round_trip_win_rate']==0 and stats['profit_factor']==1
    assert stats['average_realized_pnl']==0 and stats['rejected_orders']==0
    assert stats['gross_realized_profits']==stats['gross_realized_losses']==float(Fraction.from_float(1000/17)*5)
    trips=completed_round_trips(sim.trade_history,'A');summary=round_trip_statistics(trips)
    assert summary['break_even']==1 and summary['net_pnl']==0
    partial=trade_statistics(sim.trade_history[:2])
    assert partial['sales']==1 and partial['completed_round_trips']==0
    assert partial['profit_factor'] is None and partial['rejected_orders'] is None
    with pytest.raises(ValueError): trade_statistics(sim.trade_history,outcomes=[])
    with pytest.raises(ValueError): trade_statistics(sim.trade_history,total_fees=1)
    with pytest.raises(ValueError): round_trip_statistics([dict(net_pnl=1)])


def test_zero_trade_and_zero_loss_statistics_undefined_not_infinite():
    stats=trade_statistics([],outcomes=[])
    assert stats['transactions']==0 and stats['sales']==0 and stats['total_fees']==0
    assert stats['profit_factor'] is stats['win_rate'] is stats['average_realized_pnl'] is None
    assert stats['rejected_orders']==0
    sim=ECXTradingSimulator();sim.buy('2023-01-01','A',1,100);sim.sell('2023-01-02','A',1,100)
    fee_loss=trade_statistics(sim.trade_history)
    assert fee_loss['losing_sales']==1 and fee_loss['gross_realized_losses']==sim.total_fees_paid
    assert fee_loss['profit_factor']==0


def context():
    return dict(initial_capital=100,instrument_id='A',start='2023-01-01',end='2023-01-03',
        observation_dates=['2023-01-01','2023-01-02','2023-01-03'],valuation_convention='T02',
        fee_rate=.002,return_definition='no_flows',execution_status='executed')


@pytest.mark.parametrize('field',['initial_capital','instrument_id','start','end','observation_dates','valuation_convention','fee_rate','return_definition'])
def test_benchmark_incompatible_context_rejected(field):
    a=performance_report(history([100,110,120]),100,context=context())
    b=copy.deepcopy(a);b['context'][field]='different'
    assert compare_performance(a,b)['reason']=='incompatible_comparison_context'


def test_benchmark_differences_and_failed_order_are_explicit():
    a=performance_report(history([100,110,120]),100,context=context())
    b=performance_report(history([100,100,110]),100,context=context())
    diff=compare_performance(a,b)
    assert diff['return_difference_pp']==pytest.approx(10)
    assert diff['net_profit_difference_etb']==10
    assert diff['relative_terminal_wealth']==pytest.approx(120/110-1)
    b['context']['execution_status']='rejected'
    assert compare_performance(a,b)['reason']=='benchmark_not_executed'
    b['context']={'execution_status':'executed'}
    assert compare_performance(a,b)['reason']=='incomplete_comparison_context'
    zero=performance_report(history([100,50,0]),100,context=context())
    diff=compare_performance(a,zero)
    assert diff['status']=='partial' and diff['return_difference_pp']==120
    assert diff['relative_terminal_wealth'] is None
    assert diff['unavailable']['relative_terminal_wealth']=='nonpositive_benchmark_equity'


def test_wrappers_runner_replay_and_research_share_same_metrics_without_mutation():
    from t03_support import source_for_prices
    from src.simulation.trading_engine import backtest_strategies
    source=source_for_prices([10.,11.,12.,10.],symbol='TEST')
    result=backtest_strategies(source,'TEST',start_date='2023-01-01',execute=True)
    for name,report in result['performance_reports'].items():
        assert result['stats'][name]==display_metrics(report)
        assert report['metadata']['annual_risk_free']==.07
    assert result['benchmark_status']['status']=='executed'
    sim=result['accounts']['buy_and_hold'];points=result['portfolio_history']['buy_and_hold']
    assert points[0]['equity']==sim.initial_cash and points[0]['phase']=='initial'
    before=copy.deepcopy(vars(sim));frame=pd.DataFrame(points)
    assert compute_equity_metrics(frame,sim.initial_cash,sim)==get_strategy_stats(frame,sim.initial_cash,sim)
    assert vars(sim)==before
    rejected=backtest_strategies(source,'TEST',start_date='2023-01-01',execute=True,initial_capital=1.)
    assert rejected['benchmark_status']['status']=='unavailable'
    assert all(item['reason']=='benchmark_not_executed' for item in rejected['benchmark_comparisons'].values())


def test_external_flows_invalid_risk_free_and_inconsistent_exact_metadata_rejected():
    with pytest.raises(ValueError): performance_report(history([100,110]),100,external_flows=[1])
    for rate in (math.inf,math.nan,True,-1):
        with pytest.raises(ValueError): performance_report(history([100,110]),100,annual_risk_free=rate)
    rows=history([100,110]);rows[-1]['exact_equity']='111'
    with pytest.raises(ValueError): performance_report(rows,100)


def test_synthetic_replay_initial_nav_and_transaction_contract_preserved():
    sim=ECXTradingSimulator(100_000,allowed_symbols={'A'})
    window=pd.DataFrame(dict(trade_date=['2023-01-01','2023-01-02'],symbol='A',closing_price_birr=[100.,100.]))
    order=dict(side='BUY',symbol='A',volume_ton=1.,status='PENDING',order_type='MARKET')
    records=[];before=copy.deepcopy(vars(sim))
    result=step_replay_bar(window,sim,[order],{},records,[],0,'A')
    assert len(records)==2 and records[0]['phase']=='initial'
    assert records[0]['equity']==before['initial_cash']
    assert result['events'][0]['status']=='EXECUTED'
    report=report_from_values(records,sim.initial_cash,sim)
    assert report['metrics']['max_drawdown']>0 and report['metrics']['net_profit']==-sim.total_fees_paid
    cash=sim.cash;ledger=copy.deepcopy(sim.trade_history)
    assert sim.sell('2023-01-03','A',math.nextafter(1.,math.inf),100.)['status']=='REJECTED'
    assert sim.cash==cash and sim.trade_history==ledger


def test_fee_hurdle_retains_known_cash_endpoint_when_final_quote_is_unknown():
    from t03_support import source_for_prices,signal_service
    from scripts.fee_hurdle_experiment import run_hurdle_sweep,THRESHOLDS
    source=source_for_prices([5000.,5100.,np.nan])
    service=signal_service(source,mode='buy')
    rows=run_hurdle_sweep(source,'FIXTURE',start_date='2023-01-01',inference_service=service,model_id='ridge')
    assert len(rows)==len(THRESHOLDS)==9
    for row in rows:
        assert row['trades']==0 and row['fees_etb']==0
        assert row['final_etb']==1_000_000 and row['return_pct']==0
        assert row['performance_report']['metrics']['final_equity']==1_000_000
