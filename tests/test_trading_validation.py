"""T01 exact orders, independent numerical references and atomic state tests."""
import copy
from datetime import date, datetime
from decimal import Decimal, localcontext
from fractions import Fraction
import math

import numpy as np
import pandas as pd
import pytest

from src.simulation.trading_engine import ECXTradingSimulator
from src.simulation.validation import TradingValidationError, affordable_cash, exact_value
from src.simulation.trading_engine import step_replay_bar, backtest_strategies
from src.simulation.execution import step_ml_signal, run_ml_execution


DAY = '2025-01-02'


def independent_cost(q, price, rate):
    # A different numerical implementation from Fraction arithmetic. Products
    # of four binary64 operands terminate within this Decimal precision.
    with localcontext() as ctx:
        ctx.prec = 2000
        unit = Decimal.from_float(1000. / 17.)
        gross = Decimal.from_float(float(q)) * unit * Decimal.from_float(float(price))
        return gross * (1 + Decimal.from_float(float(rate)))


def assert_rejected_unchanged(sim, method='buy', *, code=None, **changes):
    before = copy.deepcopy(vars(sim))
    positions, history, curve = sim.positions, sim.trade_history, sim.equity_curve
    fields = dict(date=DAY, symbol='A', volume_ton=1., price_per_feresula=5000.)
    fields.update(changes)
    result = getattr(sim, method)(**fields)
    assert result['status'] == 'REJECTED'
    if code:
        assert result['code'] == code
    assert vars(sim) == before
    assert sim.positions is positions and sim.trade_history is history and sim.equity_curve is curve
    assert result['reason'] and result['context']
    return result


@pytest.mark.parametrize('value', [-1., math.nan, math.inf, -math.inf, True, False, '1000', None, [], 1+2j])
def test_invalid_initial_capital_cannot_construct_or_reset_account(value):
    with pytest.raises(TradingValidationError):
        ECXTradingSimulator(initial_cash=value)
    sim = ECXTradingSimulator()
    before = copy.deepcopy(vars(sim))
    with pytest.raises(TradingValidationError):
        sim.__init__(initial_cash=value)
    assert vars(sim) == before


@pytest.mark.parametrize('value', [-.001, 1., 2., math.nan, math.inf, -math.inf, True, False, '.002', None])
def test_fee_boundaries_reject_invalid_configuration(value):
    with pytest.raises(TradingValidationError, match='fee'):
        ECXTradingSimulator(transaction_fee_pct=value)


@pytest.mark.parametrize('rate', [0., .002, .003, math.nextafter(1., 0.)])
def test_valid_fee_rates_preserve_formula(rate):
    sim = ECXTradingSimulator(initial_cash=2_000_000., transaction_fee_pct=rate)
    result = sim.buy(DAY, 'A', 1., 5000.)
    assert result['status'] == 'EXECUTED'
    gross = 1. * (1000./17.) * 5000.
    # T02 retains the exact fee formula and moves cent formatting out of ledger.
    assert result['details']['fee'] == gross * rate
    assert sim.cash == 2_000_000. - (gross + gross * rate)


def test_zero_capital_is_valid_and_cannot_buy():
    sim = ECXTradingSimulator(initial_cash=0)
    assert sim.cash == sim.get_portfolio_valuation({}) == 0
    assert_rejected_unchanged(sim, code='insufficient_cash')


@pytest.mark.parametrize('method', ['buy','sell'])
@pytest.mark.parametrize('field', ['volume_ton', 'price_per_feresula'])
@pytest.mark.parametrize('value', [0., -1., math.nan, math.inf, -math.inf, True, np.bool_(False), '1', None, [], 1+0j])
def test_numeric_inputs_reject_without_coercion_or_mutation(method, field, value):
    sim=ECXTradingSimulator()
    if method=='sell':assert sim.buy(DAY,'A',1.,5000.)['status']=='EXECUTED'
    assert_rejected_unchanged(sim, method=method, **{field:value})


@pytest.mark.parametrize('symbol', [None, '', ' ', ' A ', '\nA', 'A\x00B', True, 5, [], {}])
def test_standalone_structural_instrument_validation(symbol):
    assert_rejected_unchanged(ECXTradingSimulator(), symbol=symbol, code='invalid_instrument')


def test_explicit_universe_rejects_unknown_and_never_substitutes():
    sim = ECXTradingSimulator(allowed_symbols={'A','B'})
    assert_rejected_unchanged(sim, symbol='C', code='unknown_instrument')
    assert sim.buy(DAY,'A',1.,5000.)['status']=='EXECUTED'
    assert_rejected_unchanged(sim, method='sell', symbol='B', code='insufficient_holdings')
    assert set(sim.positions)=={'A'}
    assert ECXTradingSimulator().buy(DAY,'SYNTHETIC-COHORT',.25,5000.)['status']=='EXECUTED'


@pytest.mark.parametrize('values', ['ABC', {'A':1}, [None], [' '], [True]])
def test_invalid_symbol_universe_is_rejected(values):
    with pytest.raises(TradingValidationError):
        ECXTradingSimulator(allowed_symbols=values)


@pytest.mark.parametrize('stamp', [None, pd.NaT, np.datetime64('NaT','ns'), math.nan, math.inf, True, 1, '', 'nonsense', '2025-02-30', 'today'])
def test_invalid_timestamp_prevents_partial_mutation(stamp):
    assert_rejected_unchanged(ECXTradingSimulator(), date=stamp, code='invalid_timestamp')


@pytest.mark.parametrize('stamp', [DAY, DAY+'T12:13:14+03:00', date(2025,1,2), datetime(2025,1,2,12), pd.Timestamp(DAY), np.datetime64(DAY)])
def test_valid_timestamp_types_preserve_existing_date_only_ledger(stamp):
    result=ECXTradingSimulator().buy(stamp,'A',.1,5000.)
    assert result['status']=='EXECUTED' and result['details']['date']==DAY


def test_exact_request_replaces_automatic_resizing():
    sim=ECXTradingSimulator()
    assert_rejected_unchanged(sim,volume_ton=50.,code='insufficient_cash')
    assert sim.buy(DAY,'A',np.float64(.12345),np.float64(5000.))['status']=='EXECUTED'
    assert sim.positions['A']['volume_ton']==.12345
    assert sim.trade_history[-1]['volume_ton']==.12345  # T02 authoritative precision


def test_minimum_and_full_residual_liquidation_have_no_increment_rule():
    sim=ECXTradingSimulator()
    assert_rejected_unchanged(sim,volume_ton=math.nextafter(.1,0.),code='minimum_quantity')
    assert sim.buy(DAY,'A',.2,5000.)['status']=='EXECUTED'
    assert_rejected_unchanged(sim,method='sell',volume_ton=.05,code='minimum_quantity')
    assert sim.sell(DAY,'A',.15,5100.)['status']=='EXECUTED'
    residual=sim.positions['A']['volume_ton']
    assert 0<residual<.1
    assert_rejected_unchanged(sim,method='sell',volume_ton=math.nextafter(residual,math.inf),code='insufficient_holdings')
    assert sim.sell(DAY,'A',residual,5200.)['status']=='EXECUTED'
    assert sim.positions['A']['volume_ton']==0.


def test_every_oversell_including_nextafter_is_rejected():
    sim=ECXTradingSimulator()
    assert sim.buy(DAY,'A',1.,5000.)['status']=='EXECUTED'
    for q in [math.nextafter(1.,math.inf),1.+5e-10,2.]:
        assert_rejected_unchanged(sim,method='sell',volume_ton=q,code='insufficient_holdings')


def test_exact_affordability_independent_binary64_reference():
    # Ceiling of an independently computed normal-scale exact cost is affordable.
    q=1.; p=5000.; rate=.002
    cost=independent_cost(q,p,rate)
    cash=float(cost)
    if Decimal.from_float(cash)<cost:
        cash=math.nextafter(cash,math.inf)
    sim=ECXTradingSimulator(initial_cash=cash,transaction_fee_pct=rate)
    result=sim.buy(DAY,'A',q,p)
    assert result['status']=='EXECUTED'
    assert Fraction(cost)==Fraction(result['numerical']['exact_requested_cost'])
    assert sim._cash_exact==Fraction(Decimal.from_float(cash))-Fraction(cost)


def test_proven_rounding_residual_is_recorded_without_fee_or_quantity_change():
    q=.1; p=.123; rate=.003; cash=.7257
    exact=independent_cost(q,p,rate)
    assert exact<=Decimal.from_float(cash)
    sim=ECXTradingSimulator(initial_cash=cash,transaction_fee_pct=rate)
    result=sim.buy(DAY,'A',q,p)
    assert result['status']=='EXECUTED' and sim.cash==0.
    proof=result['numerical']
    assert proof['cash_rounding_adjustment_etb']==math.ulp(cash)
    assert proof['affordability_cap_etb']==8*math.ulp(proof['affordability_reference_magnitude_etb'])
    assert Fraction(proof['exact_requested_cost'])==Fraction(exact)
    assert result['context']['executed_quantity_ton']==q
    assert sim.transaction_fee_pct==rate
    assert sim.execution_audit[-1]['numerical']==proof
    assert sim._cash_exact==exact_value(cash)-Fraction(exact)>=0
    for _ in range(10):
        assert_rejected_unchanged(sim,volume_ton=.1,price_per_feresula=1e-20,code='insufficient_cash')


@pytest.mark.parametrize('ulps,accepted', [(0,True),(1,True),(7,True),(8,True),(9,False)])
def test_eight_ulp_cap_with_independently_affordable_exact_quote(ulps,accepted):
    cash=1.
    floating=1.+ulps*math.ulp(1.)
    # Synthetic boundary injection tests the gate; production obtains exact cost
    # independently from q/conversion/price/rate, never caller-supplied totals.
    if accepted:
        after,balance,proof=affordable_cash(cash,Fraction(1),floating,Fraction(1))
        assert after==0 and balance==0
        assert proof['cash_rounding_adjustment_etb']==floating-cash
    else:
        with pytest.raises(TradingValidationError,match='bound'):
            affordable_cash(cash,Fraction(1),floating,Fraction(1))


def test_genuine_deficit_inside_cap_is_rejected_even_if_float_cost_looks_affordable():
    q=1.;p=5000.;rate=.002
    cost=independent_cost(q,p,rate)
    cash=math.nextafter(float(cost),-math.inf)
    assert 0<cost-Decimal.from_float(cash)<Decimal.from_float(8*math.ulp(cash))
    assert_rejected_unchanged(ECXTradingSimulator(initial_cash=cash),code='insufficient_cash')
    # A rounded-down visible cost cannot override a real exact-reference deficit.
    with pytest.raises(TradingValidationError):
        affordable_cash(1.,Fraction(1),1.,Fraction(1)+Fraction(1,2**60))


def test_exact_cash_shadow_prevents_spending_a_rounded_up_balance():
    sim=ECXTradingSimulator(initial_cash=1_000_000.,transaction_fee_pct=0.)
    exact_initial=sim._cash_exact
    assert sim.buy(DAY,'A',.1,1.)['status']=='EXECUTED'
    assert sim._cash_exact==exact_initial-Fraction(independent_cost(.1,1.,0.))
    # The gate always includes exact cash even when displayed cash is larger.
    with pytest.raises(TradingValidationError):
        affordable_cash(1.,Fraction(1)-Fraction(1,2**60),1.,Fraction(1))


@pytest.mark.parametrize('changes', [dict(volume_ton=1e308),dict(price_per_feresula=1e308)])
def test_extreme_finite_calculation_overflow_is_atomic(changes):
    assert_rejected_unchanged(ECXTradingSimulator(initial_cash=1e308),code='calculation_overflow',**changes)


@pytest.mark.parametrize('kind', ['cash','fee','position','ledger','curve'])
def test_corrupt_existing_state_is_not_repaired(kind):
    sim=ECXTradingSimulator()
    if kind=='cash':sim.cash=-1.
    elif kind=='fee':sim.transaction_fee_pct=math.nan
    elif kind=='position':sim.positions['A']={'volume_ton':math.inf,'avg_price_per_feresula':1.}
    elif kind=='ledger':sim.trade_history.append({'fee':1.})
    else:sim.equity_curve.append({'equity':math.inf})
    assert_rejected_unchanged(sim,code='invalid_state')


def test_preparation_and_post_commit_failure_restore_entire_state(monkeypatch):
    sim=ECXTradingSimulator()
    sim.fee_total=12.;sim.realized_pnl=-5.;sim.trade_count=3;sim.portfolio_history=[{'nav':10.}]
    def fail_record(*args,**kwargs):raise RuntimeError('record failure')
    with monkeypatch.context() as patch:
        patch.setattr(ECXTradingSimulator,'_build_trade_record',fail_record)
        assert_rejected_unchanged(sim,code='execution_failure')
    original=ECXTradingSimulator._commit_transaction
    def fail_after_commit(self,proposed):
        original(self,proposed)
        raise RuntimeError('injected commit failure')
    with monkeypatch.context() as patch:
        patch.setattr(ECXTradingSimulator,'_commit_transaction',fail_after_commit)
        assert_rejected_unchanged(sim,code='execution_failure')


def test_mixed_sequence_rejections_preview_and_fee_inclusive_pnl_formula():
    sim=ECXTradingSimulator(initial_cash=2_000_000.)
    before=copy.deepcopy(vars(sim))
    assert sim.preview_order('BUY',DAY,'A',1.,5000.)['status']=='VALIDATED'
    assert vars(sim)==before
    assert sim.buy(DAY,'A',1.,5000.)['status']=='EXECUTED'
    for _ in range(3):assert_rejected_unchanged(sim,volume_ton=-1.)
    assert sim.buy(DAY,'A',2.,5100.)['status']=='EXECUTED'
    average=(1.*5000.+2.*5100.)/3.
    assert sim.positions['A']['avg_price_per_feresula']==average
    result=sim.sell('2025-01-03','A',.5,5200.)
    gross=.5*(1000./17.)*5200.; fee=gross*.002
    assert result['status']=='EXECUTED'
    # T02 correction: allocate both purchases' entry fees with weighted basis.
    exact_gross=Fraction(independent_cost(.5,5200.,0.))
    exact_basis=(Fraction(independent_cost(1.,5000.,.002))+Fraction(independent_cost(2.,5100.,.002)))/6
    assert result['details']['realized_pnl']==float(exact_gross*(1-exact_value(.002))-exact_basis)
    assert len(sim.trade_history)==3


def test_invalid_mark_fails_without_mutating_and_fallback_formula_is_preserved():
    sim=ECXTradingSimulator()
    assert sim.buy(DAY,'A',1.,5000.)['status']=='EXECUTED'
    assert sim.get_portfolio_valuation({})==sim.cash+1.*(1000./17.)*5000.
    before=copy.deepcopy(vars(sim))
    with pytest.raises(TradingValidationError):sim.get_portfolio_valuation({'A':math.nan})
    assert vars(sim)==before


def test_truly_exact_zero_fee_boundary_and_finite_sell_cash_overflow():
    unit=1000./17.
    sim=ECXTradingSimulator(initial_cash=unit,transaction_fee_pct=0.)
    assert sim.buy(DAY,'A',1.,1.)['status']=='EXECUTED'
    assert sim.cash==0 and sim._cash_exact==0
    huge=ECXTradingSimulator(initial_cash=1e308)
    assert huge.buy(DAY,'A',.1,1.)['status']=='EXECUTED'
    assert_rejected_unchanged(huge,method='sell',volume_ton=.1,price_per_feresula=2e307,code='calculation_overflow')


@pytest.mark.parametrize('action', ['buy','HOLD','TRANSFER',None,1,True,[]])
def test_invalid_direction_has_explicit_outcome_and_no_state_change(action):
    sim=ECXTradingSimulator()
    before=copy.deepcopy(vars(sim))
    result=sim.preview_order(action,DAY,'A',1.,5000.)
    assert result['status']=='REJECTED' and result['code']=='invalid_direction'
    assert vars(sim)==before


def test_numerically_valid_external_book_mutation_is_not_concealed():
    sim=ECXTradingSimulator()
    sim.positions['A']={'volume_ton':1.,'avg_price_per_feresula':5000.}
    assert_rejected_unchanged(sim,code='invalid_state')


def test_repeated_rounding_sensitive_round_trips_do_not_mint_spendable_cash():
    # Fixed, independently checked double-rounding witness (no search-dependent
    # test). The first debit exceeds displayed cash by one ULP, but the exact
    # product is covered. Subsequent rounded sale credits must not mint money.
    q,price=4.649603644544505,6817.026438395579
    exact=Fraction(independent_cost(q,price,0.))
    cash=float(exact)
    if Fraction.from_float(cash)<exact:cash=math.nextafter(cash,math.inf)
    assert q*(1000./17.)*price>cash
    sim=ECXTradingSimulator(initial_cash=cash,transaction_fee_pct=0.)
    initial=Fraction.from_float(cash)
    for i in range(25):
        result=sim.buy(DAY,'A',q,price)
        assert result['status']=='EXECUTED'
        if i==0:assert result['numerical']['cash_rounding_adjustment_etb']>0
        assert sim.sell(DAY,'A',q,price)['status']=='EXECUTED'
        assert sim._cash_exact==initial
    # Displayed money rounded up by a sale is never extra exact purchasing power.
    q_more=math.nextafter(q,math.inf)
    assert Fraction(independent_cost(q_more,price,0.))>initial
    assert_rejected_unchanged(sim,volume_ton=q_more,price_per_feresula=price,code='insufficient_cash')


def replay_fixture():
    frame=pd.DataFrame(dict(trade_date=['2025-01-01',DAY,'2025-01-03'],symbol=['A']*3,
                            closing_price_birr=[5000.,5100.,5200.]))
    order=dict(id=1,submitted_t=0,symbol='A',side='BUY',order_type='MARKET',volume_ton=.1,
               limit_price=None,stop_loss=None,take_profit=None,status='PENDING')
    return frame,order


@pytest.mark.parametrize('changes,code', [({'side':'UNKNOWN'},'invalid_direction'),
    ({'symbol':'B'},'unknown_instrument'),({'volume_ton':True},'invalid_quantity'),
    ({'volume_ton':'1'},'invalid_quantity'),({'volume_ton':math.nan},'invalid_quantity'),
    ({'volume_ton':50.},'insufficient_cash'),({'order_type':'FAKE'},'invalid_order_type'),
    ({'order_type':'LIMIT','limit_price':None},'invalid_limit_price'),
    ({'limit_price':math.inf},'invalid_limit_price'),({'stop_loss':math.nan},'invalid_stop_loss')])
def test_replay_uses_shared_validation_and_rejections_create_no_fill(changes,code):
    frame,order=replay_fixture();order.update(changes)
    sim=ECXTradingSimulator(allowed_symbols={'A'})
    before=copy.deepcopy(vars(sim));brackets={};history=[];markers=[]
    result=step_replay_bar(frame,sim,[order],brackets,history,markers,0,'A')
    assert result['events'][0]['status']=='REJECTED' and result['events'][0]['code']==code
    assert vars(sim)==before and brackets=={} and markers==[]
    # Advancing a VALID market bar still records its NAV; it is not a trade or
    # an account portfolio-history mutation. T07 replay chronology is unchanged.
    # T04 adds the actual initial pre-transaction point, preserving the same
    # subsequent NAV and every financial-state/rejection assertion above.
    assert len(history)==2 and result['next_t']==1 and sim.equity_curve==[]
    assert history[0]['phase']=='initial' and history[0]['equity']==sim.initial_cash
    assert history[1]['equity']==sim.initial_cash and history[1]['cumulative_fees']==0


@pytest.mark.parametrize('field,value', [('closing_price_birr',math.nan),('closing_price_birr',True),
    ('closing_price_birr','5000'),('trade_date',None),('symbol','B')])
def test_invalid_execution_row_does_not_advance_or_mutate_any_execution_collection(field,value):
    frame,order=replay_fixture()
    frame[field]=frame[field].astype(object);frame.loc[1,field]=value
    sim=ECXTradingSimulator(allowed_symbols={'A'});before=copy.deepcopy(vars(sim))
    pending=[order];brackets={};history=[];markers=[]
    result=step_replay_bar(frame,sim,pending,brackets,history,markers,0,'A')
    assert result['next_t']==0 and result['valuation'] is None
    assert vars(sim)==before and pending==[order] and history==markers==[] and brackets=={}


def test_mixed_replay_orders_keep_completed_valid_fill_and_reject_other_instrument():
    frame,order=replay_fixture();other=dict(order,id=2,symbol='B')
    sim=ECXTradingSimulator(allowed_symbols={'A','B'});history=[];markers=[]
    result=step_replay_bar(frame,sim,[order,other],{},history,markers,0,'A')
    assert [e['status'] for e in result['events']]==['EXECUTED','REJECTED']
    assert result['events'][1]['code']=='instrument_mismatch'
    assert list(sim.positions)==['A'] and len(sim.trade_history)==len(markers)==1


@pytest.mark.parametrize('bracket', [None, {'entry_bar':True}, {'entry_bar':0,'stop_loss':math.nan}])
def test_malformed_resting_bracket_cannot_allow_a_partial_fill(bracket):
    frame,order=replay_fixture()
    # None means absent, so use a non-mapping malformed state in that case.
    brackets={'A':[] if bracket is None else bracket}
    sim=ECXTradingSimulator(allowed_symbols={'A'});before=copy.deepcopy(vars(sim))
    history=[];markers=[];pending=[order]
    result=step_replay_bar(frame,sim,pending,brackets,history,markers,0,'A')
    assert result['events'][0]['status']=='REJECTED' and result['next_t']==0
    assert vars(sim)==before and history==markers==[] and pending==[order]


@pytest.mark.parametrize('signal', [None,math.nan,math.inf,'0.02',True])
def test_invalid_ml_signal_has_no_fabricated_action_or_financial_side_effect(signal):
    sim=ECXTradingSimulator();before=copy.deepcopy(vars(sim))
    with pytest.raises(TradingValidationError):step_ml_signal(sim,'A',DAY,5000.,signal)
    assert vars(sim)==before


def test_malformed_execution_vectors_cannot_apply_a_valid_prefix():
    sim=ECXTradingSimulator();before=copy.deepcopy(vars(sim))
    with pytest.raises(TradingValidationError):run_ml_execution(sim,'A',[5000.,5100.],[DAY],[.02,.02])
    with pytest.raises(TradingValidationError):run_ml_execution(sim,'A',[5000.,math.nan],[DAY,DAY],[.02,.02])
    assert vars(sim)==before


def test_zero_account_is_valid_and_percentage_backtest_returns_are_explicitly_unavailable():
    frame,_=replay_fixture()
    result=backtest_strategies(frame,'A',initial_capital=0,feature_path=None)
    assert result['status']=='unavailable'  # Invalid legacy source still rejects.
    from t03_support import source_for_prices
    source=source_for_prices([10.,11.,12.],symbol='A')
    result=backtest_strategies(source,'A',initial_capital=0,start_date='2023-01-01',execute=True)
    assert result['benchmark_status']['status']=='unavailable'
    for report in result['performance_reports'].values():
        assert report['metrics']['net_profit']==0
        assert report['metrics']['total_return'] is None
        assert report['unavailable']['total_return']=='zero_initial_capital'


def test_existing_valid_synthetic_execution_goldens_remain_exact():
    import json
    from pathlib import Path
    record=json.loads((Path(__file__).resolve().parents[1]/'reports/validation/T01/baseline_behavior.json').read_text())
    for golden in record['legitimate_execution_goldens']:
        sim=ECXTradingSimulator(initial_cash=golden['initial_cash'],transaction_fee_pct=golden['fee'])
        for i,(action,q,price) in enumerate(golden['operations']):
            if q=='ALL':q=sim.positions['FIXTURE']['volume_ton']
            result=(sim.buy if action=='BUY' else sim.sell)(f'2025-01-{i+2:02d}','FIXTURE',q,price)
            assert result['status']=='EXECUTED'
        # T02 intentionally corrects P&L, clears flat basis, and keeps full ledger
        # precision. Preserve all cash, holdings, quote-average and old display
        # comparisons; the fee-exclusive historical P&L is explicitly identified.
        for key in ('initial_cash','cash','transaction_fee_pct','equity_curve'):
            assert vars(sim)[key]==golden['state'][key]
        for symbol,old in golden['state']['positions'].items():
            assert sim.positions[symbol]['volume_ton']==old['volume_ton']
            assert sim.positions[symbol]['avg_price_per_feresula']==(old['avg_price_per_feresula'] if old['volume_ton'] else 0.)
        assert len(sim.trade_history)==len(golden['state']['trade_history'])
        for current,old in zip(sim.trade_history,golden['state']['trade_history']):
            for key in ('date','action','symbol'):assert current[key]==old[key]
            for key in ('volume_ton','price_feresula','trade_value','fee','cash_balance'):
                assert round(current[key],3 if key=='volume_ton' else 2)==old[key]
            if 'realized_pnl' in old:
                assert round(current['realized_pnl']+current['allocated_entry_fee'],2)==old['realized_pnl']
