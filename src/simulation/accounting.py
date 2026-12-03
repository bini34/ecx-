"""T02 weighted-average accounting on T01's exact binary64 references.

Rational strings are authoritative, JSON-safe amounts. Floats are full-precision
projections for existing consumers; rounding belongs exclusively to presentation.
No FIFO, future exit fees, exchange rounding rule or different cash policy.
"""
from fractions import Fraction

from src.simulation.validation import TradingValidationError, exact_value, finite_calculation, number

SCHEMA='ecx-accounting-t02-v1'


def projection(value):
    try:
        result=float(value)
    except (OverflowError,ValueError) as exc:
        raise TradingValidationError('calculation_overflow','Accounting amount cannot be represented finitely.') from exc
    finite_calculation(result)
    return result


def amount(record,key):
    value=record[key]
    if not isinstance(value,str):
        raise ValueError('An exact accounting amount must be a rational string.')
    return Fraction(value)


def position_after(current,action,q,volume,average,unit,gross,fee):
    basis=amount(current,'cost_basis_exact') if current else Fraction(0)
    entry=amount(current,'entry_fees_exact') if current else Fraction(0)
    allocated=allocated_entry=pnl=Fraction(0)
    if action=='BUY':
        basis+=gross+fee
        entry+=fee
    else:
        held=current['volume_ton']
        proportion=Fraction(1) if q==held else exact_value(q)/exact_value(held)
        allocated=basis*proportion
        allocated_entry=entry*proportion
        basis-=allocated
        entry-=allocated_entry
        pnl=gross-fee-allocated
    position=dict(volume_ton=volume,avg_price_per_feresula=average if volume else 0.,
        cost_basis_etb=projection(basis),cost_basis_exact=str(basis),
        entry_fees_remaining_etb=projection(entry),entry_fees_exact=str(entry),
        avg_cost_per_feresula=projection(basis/(exact_value(volume)*exact_value(unit))) if volume else 0.)
    return position,allocated,allocated_entry,pnl


def validate(state,unit):
    fees=state['_fees_exact']; realized=state['_realized_exact']
    if not isinstance(fees,Fraction) or not isinstance(realized,Fraction) or fees<0:
        raise ValueError('Invalid exact fee/realized state')
    projection(fees);projection(realized)
    basis=Fraction(0)
    for pos in state['positions'].values():
        b=amount(pos,'cost_basis_exact');e=amount(pos,'entry_fees_exact')
        if not 0<=e<=b:raise ValueError('Invalid remaining acquisition cost')
        q=pos['volume_ton']
        avg=b/(exact_value(q)*exact_value(unit)) if q else Fraction(0)
        if not q and (b or e or pos['avg_price_per_feresula']):
            raise ValueError('Flat position retains acquisition cost')
        for key,expected in [('cost_basis_etb',b),('entry_fees_remaining_etb',e),('avg_cost_per_feresula',avg)]:
            if number(pos[key],key,minimum=0)!=projection(expected):
                raise ValueError('Accounting projection is inconsistent: '+key)
        basis+=b
    projection(basis)
    if state['_cash_exact']+basis-exact_value(state['initial_cash'])!=realized:
        raise ValueError('Exact cash/acquisition/realized reconciliation failed')
    if state['trade_history']:
        final=state['trade_history'][-1]['accounting']
        if (final['schema']!=SCHEMA or amount(final,'cumulative_fees')!=fees
                or amount(final,'cumulative_realized')!=realized
                or amount(final,'cash_after')!=state['_cash_exact']):
            raise ValueError('Ledger and exact account totals differ')


def summary(state,unit,marks,public_equity):
    positions={};market=Fraction(0);unrealized=Fraction(0)
    for symbol,pos in state['positions'].items():
        if pos['volume_ton']==0:continue
        price=number(marks.get(symbol,pos['avg_price_per_feresula']),'mark_price',positive=True)
        value=exact_value(pos['volume_ton'])*exact_value(unit)*exact_value(price)
        basis=amount(pos,'cost_basis_exact');gain=value-basis
        market+=value;unrealized+=gain
        positions[symbol]=dict(market_value_etb=projection(value),cost_basis_etb=projection(basis),
            unrealized_pnl_etb=projection(gain),avg_cost_per_feresula=pos['avg_cost_per_feresula'],
            exact_market_value=str(value),exact_unrealized_pnl=str(gain))
    reference_equity=state['_cash_exact']+market
    realized=state['_realized_exact']
    if reference_equity-exact_value(state['initial_cash'])!=realized+unrealized:
        raise TradingValidationError('invalid_state','Exact realized/unrealized reconciliation failed.')
    residual=exact_value(public_equity)-reference_equity
    return dict(cash=state['cash'],portfolio_equity=public_equity,
        cumulative_realized_pnl=projection(realized),unrealized_pnl=projection(unrealized),
        total_fees_paid=projection(state['_fees_exact']),remaining_cost_basis=projection(sum(
            (amount(p,'cost_basis_exact') for p in state['positions'].values()),Fraction(0))),
        reconciliation_difference_etb=projection(residual),positions=positions,
        exact=dict(cash=str(state['_cash_exact']),portfolio_equity=str(reference_equity),
            realized_pnl=str(realized),unrealized_pnl=str(unrealized),fees=str(state['_fees_exact']),
            public_equity_minus_reference=str(residual)))
