"""T02 independent Decimal oracles, exact conservation and consumer regressions."""
import copy
from decimal import Decimal, localcontext
from fractions import Fraction
import json
import math

import pytest

from src.simulation.trading_engine import ECXTradingSimulator, compute_equity_metrics, step_replay_bar
from src.simulation.execution import completed_round_trips
from src.simulation.validation import exact_value

DAY='2025-01-02'


def d(value):return Decimal.from_float(float(value))


def rational(value):
    f=Fraction(value)
    return Decimal(f.numerator)/Decimal(f.denominator)


def close_decimal(a,b):
    # Decimal division may repeat; 2,000-digit independent operations leave this
    # deliberately stricter than any binary64 reporting precision. Production
    # monetary conservation is asserted EXACTLY below, with no such tolerance.
    assert abs(a-b)<=Decimal('1e-1900')*max(Decimal(1),abs(a),abs(b))


class Oracle:
    def __init__(self,capital,fee):
        self.cash=d(capital);self.initial=d(capital);self.fee=d(fee)
        self.public_cash=float(capital)
        self.realized=Decimal(0);self.fees=Decimal(0);self.positions={}

    def apply(self,side,symbol,q,p):
        held,basis,entry=self.positions.get(symbol,(0.,Decimal(0),Decimal(0)))
        gross=d(q)*d(1000./17.)*d(p);fee=gross*self.fee
        floating_gross=(q*(1000./17.))*p
        floating_fee=floating_gross*float(self.fee)
        if side=='BUY':
            proposed=self.public_cash-(floating_gross+floating_fee)
            if proposed<0:
                assert gross+fee<=d(self.public_cash)
                assert -proposed<=8*math.ulp(max(self.public_cash,floating_gross+floating_fee))
                proposed=0.
            self.public_cash=proposed
        else:
            self.public_cash+=floating_gross-floating_fee
        if side=='BUY':
            self.cash-=gross+fee;basis+=gross+fee;entry+=fee;held+=q
        else:
            ratio=Decimal(1) if q==held else d(q)/d(held)
            allocation=basis*ratio;basis-=allocation;entry-=entry*ratio
            self.cash+=gross-fee;self.realized+=gross-fee-allocation;held-=q
        self.fees+=fee
        self.positions[symbol]=(held,basis,entry)

    def verify(self,sim,marks):
        view=sim.accounting_summary(marks)
        assert sim.cash==self.public_cash
        close_decimal(rational(view['exact']['cash']),self.cash)
        close_decimal(rational(view['exact']['realized_pnl']),self.realized)
        close_decimal(rational(view['exact']['fees']),self.fees)
        unreal=Decimal(0)
        for symbol,(held,basis,entry) in self.positions.items():
            pos=sim.positions[symbol]
            assert pos['volume_ton']==held
            close_decimal(rational(pos['cost_basis_exact']),basis)
            close_decimal(rational(pos['entry_fees_exact']),entry)
            if held:
                unreal+=d(held)*d(1000./17.)*d(marks.get(symbol,pos['avg_price_per_feresula']))-basis
            else:
                assert pos['cost_basis_etb']==pos['avg_cost_per_feresula']==pos['avg_price_per_feresula']==0
        close_decimal(rational(view['exact']['unrealized_pnl']),unreal)
        eq=Fraction(view['exact']['portfolio_equity'])
        assert eq-exact_value(sim.initial_cash)==Fraction(view['exact']['realized_pnl'])+Fraction(view['exact']['unrealized_pnl'])
        assert sim._cash_exact+sum((Fraction(p['cost_basis_exact']) for p in sim.positions.values()),Fraction(0))-exact_value(sim.initial_cash)==sim._realized_exact
        assert exact_value(view['portfolio_equity'])-eq==Fraction(view['exact']['public_equity_minus_reference'])
        assert sim.total_fees_paid==float(sim._fees_exact)
        assert sim.cumulative_realized_pnl==float(sim._realized_exact)
        return view


@pytest.mark.parametrize('exit_price,fee',[(5000.,.002),(5500.,.002),(4500.,.002),(5000.,0.),(5500.,0.),(4500.,0.),(5000.,.003)])
def test_independent_flat_profitable_losing_and_zero_fee_round_trips(exit_price,fee):
    with localcontext() as ctx:
        ctx.prec=2000
        sim=ECXTradingSimulator(transaction_fee_pct=fee);ref=Oracle(sim.initial_cash,fee)
        for action,p in [('BUY',5000.),('SELL',exit_price)]:
            result=(sim.buy if action=='BUY' else sim.sell)(DAY,'A',1.,p)
            assert result['status']=='EXECUTED'
            ref.apply(action,'A',1.,p);ref.verify(sim,{'A':p})
        assert sim._realized_exact==sim._cash_exact-exact_value(sim.initial_cash)
        assert Fraction(sim.positions['A']['cost_basis_exact'])==0
        if exit_price==5000.:
            assert sim._realized_exact==-sim._fees_exact
            if fee==.002:assert sim.cumulative_realized_pnl==pytest.approx(-1176.470588235294)


@pytest.mark.parametrize('fee',[0.,.002,.19])
def test_multiple_buys_repeated_partial_sales_and_isolated_instruments(fee):
    operations=[('BUY','A',1.1,5000.123),('BUY','B',.25,4000.),('BUY','A',.7,6100.456),
                ('SELL','A',.2,5300.),('BUY','A',.15,4700.),('SELL','B','ALL',4200.),
                ('SELL','A',.3,6400.),('SELL','A',.1,6200.),('SELL','A','ALL',5900.)]
    with localcontext() as ctx:
        ctx.prec=2000
        sim=ECXTradingSimulator(initial_cash=3e6,transaction_fee_pct=fee,allowed_symbols={'A','B'})
        ref=Oracle(sim.initial_cash,fee)
        for action,symbol,q,p in operations:
            if q=='ALL':q=sim.positions[symbol]['volume_ton']
            old_other=copy.deepcopy(sim.positions.get('B' if symbol=='A' else 'A'))
            out=(sim.buy if action=='BUY' else sim.sell)(DAY,symbol,q,p)
            assert out['status']=='EXECUTED',out
            ref.apply(action,symbol,q,p);ref.verify(sim,{'A':5100.,'B':4300.})
            assert sim.positions.get('B' if symbol=='A' else 'A')==old_other
        assert sim._realized_exact==sim._cash_exact-exact_value(sim.initial_cash)


def test_fee_inclusive_weighted_average_and_entry_fee_allocation():
    sim=ECXTradingSimulator(initial_cash=3e6)
    sim.buy(DAY,'A',1.,5000.);sim.buy(DAY,'A',2.,6000.)
    basis=Fraction(sim.positions['A']['cost_basis_exact']);entry=Fraction(sim.positions['A']['entry_fees_exact'])
    assert sim.positions['A']['avg_price_per_feresula']==(5000.+12000.)/3
    assert sim.positions['A']['avg_cost_per_feresula']==float(basis/(3*exact_value(1000./17.)))
    sale=sim.sell(DAY,'A',1.,7000.)['details'];a=sale['accounting']
    assert Fraction(a['allocated_cost_basis'])==basis/3
    assert Fraction(a['allocated_entry_fee'])==entry/3
    assert Fraction(sim.positions['A']['cost_basis_exact'])==basis*2/3
    assert Fraction(a['realized_pnl'])==Fraction(a['gross'])-Fraction(a['fee'])-basis/3


def test_small_exact_residual_liquidation_has_no_basis_residual():
    sim=ECXTradingSimulator();sim.buy(DAY,'A',.15,5000.)
    assert sim.sell(DAY,'A',.1,5100.)['status']=='EXECUTED'
    held=sim.positions['A']['volume_ton'];assert 0<held<.1
    before=Fraction(sim.positions['A']['cost_basis_exact'])
    out=sim.sell(DAY,'A',held,5200.)
    assert out['status']=='EXECUTED'
    assert Fraction(out['details']['accounting']['allocated_cost_basis'])==before
    assert Fraction(sim.positions['A']['cost_basis_exact'])==Fraction(sim.positions['A']['entry_fees_exact'])==0
    assert sim._realized_exact==sim._cash_exact-exact_value(sim.initial_cash)


def test_authoritative_ledger_survives_json_and_reconstructs_complete_financial_state():
    sim=ECXTradingSimulator()
    for action,q,p in [('BUY',.123456789,5000.123456789),('BUY',.234567891,4000.987654321),('SELL',.1,6000.111111111)]:
        assert (sim.buy if action=='BUY' else sim.sell)(DAY,'A',q,p)['status']=='EXECUTED'
    ledger=json.loads(json.dumps(sim.trade_history,allow_nan=False));last=ledger[-1]['accounting']
    assert ledger[0]['volume_ton']==.123456789 and ledger[0]['price_feresula']==5000.123456789
    assert ledger[0]['fee']!=round(ledger[0]['fee'],2)
    cash=exact_value(sim.initial_cash);fees=realized=Fraction(0);positions={}
    for record in ledger:
        a=record['accounting'];g=Fraction(a['gross']);f=Fraction(a['fee'])
        assert Fraction(a['cash_before'])==cash
        cash+=(-g-f) if record['action']=='BUY' else g-f
        fees+=f;realized+=Fraction(a['realized_pnl']);positions[record['symbol']]=a['position_after']
        assert cash==Fraction(a['cash_after'])
    assert cash==sim._cash_exact and fees==sim._fees_exact and realized==sim._realized_exact
    assert positions==sim.positions and ledger[-1]['cash_balance']==sim.cash
    assert last['holding_representation_error'] is not None


def test_rounding_sensitive_repetition_and_affordability_guards_remain():
    q,p=4.649603644544505,6817.026438395579
    sim=ECXTradingSimulator(initial_cash=1864498.2925247252,transaction_fee_pct=0.)
    for i in range(30):
        out=sim.buy(DAY,'A',q,p);assert out['status']=='EXECUTED'
        if i==0:assert out['numerical']['cash_rounding_adjustment_etb']>0
        assert sim.sell(DAY,'A',q,p)['status']=='EXECUTED'
        assert sim._realized_exact==0 and sim._cash_exact==exact_value(sim.initial_cash)
    before=copy.deepcopy(vars(sim))
    assert sim.buy(DAY,'A',math.nextafter(q,math.inf),p)['code']=='insufficient_cash'
    assert vars(sim)==before
    residual=ECXTradingSimulator(initial_cash=.7257,transaction_fee_pct=.003)
    assert residual.buy(DAY,'A',.1,.123)['status']=='EXECUTED'
    assert residual.trade_history[-1]['accounting']['cash_rounding_adjustment_etb']>0
    residual.sell(DAY,'A',.1,.123)
    assert residual._realized_exact==-residual._fees_exact


@pytest.mark.parametrize('kind',['oversell','nextafter_oversell','bad_symbol','bad_date','nan','infinity','overflow','below_minimum'])
def test_rejections_preserve_new_and_existing_account_state(kind):
    sim=ECXTradingSimulator(allowed_symbols={'A'});sim.buy(DAY,'A',1.,5000.)
    before=copy.deepcopy(vars(sim));q=1.;p=5100.;symbol='A';date=DAY
    if kind=='oversell':q=2.
    elif kind=='nextafter_oversell':q=math.nextafter(1.,math.inf)
    elif kind=='bad_symbol':symbol='B'
    elif kind=='bad_date':date=None
    elif kind=='nan':p=math.nan
    elif kind=='infinity':q=math.inf
    elif kind=='overflow':p=1e308
    else:q=.05
    assert sim.sell(date,symbol,q,p)['status']=='REJECTED'
    assert vars(sim)==before


@pytest.mark.parametrize('field',['_fees_exact','_realized_exact','cost_basis_etb','cost_basis_exact','avg_cost_per_feresula'])
def test_invalid_accounting_state_rejects_without_repair(field):
    sim=ECXTradingSimulator();sim.buy(DAY,'A',1.,5000.)
    if field.startswith('_'):setattr(sim,field,math.inf)
    else:sim.positions['A'][field]=math.nan
    before=copy.deepcopy(vars(sim))
    assert sim.sell(DAY,'A',1.,5100.)['code']=='invalid_state'
    # NaN equality is not meaningful; compare the unchanged object's identity
    # plus representations for deliberately corrupted states.
    assert repr(vars(sim))==repr(before)


@pytest.mark.parametrize('stage',['record','commit'])
def test_failure_rolls_back_basis_fees_realized_and_ledger(monkeypatch,stage):
    sim=ECXTradingSimulator();sim.buy(DAY,'A',1.,5000.);before=copy.deepcopy(vars(sim))
    if stage=='record':
        def fail(*a,**kw):raise RuntimeError('synthetic record failure')
        monkeypatch.setattr(ECXTradingSimulator,'_build_trade_record',fail)
    else:
        commit=ECXTradingSimulator._commit_transaction
        def fail(self,proposed):commit(self,proposed);raise RuntimeError('synthetic post-commit failure')
        monkeypatch.setattr(ECXTradingSimulator,'_commit_transaction',fail)
    assert sim.sell(DAY,'A',.5,5200.)['code']=='execution_failure'
    assert vars(sim)==before


def test_research_cycles_and_replay_use_the_engine_net_accounting():
    import pandas as pd
    sim=ECXTradingSimulator(allowed_symbols={'A'});sim.buy(DAY,'A',.4,5000.);sim.buy(DAY,'A',.6,5500.)
    sim.sell(DAY,'A',.2,5700.);assert completed_round_trips(sim.trade_history,'A')==[]
    frame=pd.DataFrame(dict(trade_date=[DAY,'2025-01-03'],symbol=['A','A'],closing_price_birr=[5700.,5800.]))
    order=dict(side='SELL',symbol='A',volume_ton=sim.positions['A']['volume_ton'],status='PENDING',order_type='MARKET')
    result=step_replay_bar(frame,sim,[order],{},[],[],0,'A')
    assert result['events'][0]['status']=='EXECUTED'
    original=copy.deepcopy(sim.trade_history);trips=completed_round_trips(sim.trade_history,'A')
    assert len(trips)==1 and Fraction(trips[0]['exact_net_pnl'])==sim._realized_exact
    assert sim.trade_history==original
    metrics=compute_equity_metrics(pd.Series([sim.initial_cash,sim.cash]),sim.initial_cash,sim)
    assert metrics['Total Fees Paid (ETB)']==sim.total_fees_paid  # T04 rounds only at presentation.
    assert trips[0]['total_fee']==sim.total_fees_paid
    assert trips[0]['net_pnl']==sim.cumulative_realized_pnl
    assert sim.get_portfolio_valuation({})==sim.cash


def test_legacy_rounded_ledger_is_not_silently_reconstructed():
    with pytest.raises(ValueError,match='Authoritative T02'):
        completed_round_trips([dict(symbol='A',action='BUY',volume_ton=1.,price_feresula=5000.,trade_value=294117.65,fee=588.24)],'A')


def test_no_future_exit_fee_and_same_legacy_fallback_mark():
    sim=ECXTradingSimulator();sim.buy(DAY,'A',1.,5000.)
    summary=sim.accounting_summary({})
    assert sim.get_portfolio_valuation({})==sim.get_portfolio_valuation({'A':5000.})
    assert Fraction(summary['exact']['unrealized_pnl'])==-sim._fees_exact
    assert summary['total_fees_paid']==float(Fraction(sim.trade_history[0]['accounting']['fee']))


def test_zero_capital_account_has_a_finite_reconciled_accounting_summary():
    sim=ECXTradingSimulator(initial_cash=0)
    view=sim.accounting_summary({})
    assert view['portfolio_equity']==view['unrealized_pnl']==view['cumulative_realized_pnl']==view['total_fees_paid']==0
    assert Fraction(view['exact']['portfolio_equity'])==0


def test_overflowing_cumulative_fees_rejects_even_when_quote_cash_and_pnl_are_finite():
    sim=ECXTradingSimulator(initial_cash=1.2e308,transaction_fee_pct=.9)
    assert sim.buy(DAY,'A',.1,1e307)['status']=='EXECUTED'
    before=copy.deepcopy(vars(sim))
    result=sim.sell(DAY,'A',.1,2.8e307)
    assert result['status']=='REJECTED' and result['code']=='calculation_overflow'
    assert vars(sim)==before
