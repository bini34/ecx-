"""B01 shared existing ML execution policy and ledger-only reporting.

This preserves the current simulator's rules/defects. No new fill, fee, cost-basis
or risk policy. Engine epsilon=1e-9 and research epsilon=0 remain explicit.
"""
from src.contracts import ExecutionLedger
from src.config import MIN_HOLD_BARS,ML_THRESHOLD
from src.simulation.validation import number, symbol_key, timestamp, finite_calculation, TradingValidationError,validate_order_fields
from src.simulation.accounting import SCHEMA, amount, projection
from fractions import Fraction
from dataclasses import dataclass,asdict


@dataclass(frozen=True)
class FrozenOrder:
    side:str
    instrument_id:str
    decision_observation_id:str
    decision_date:str
    decision_price:float
    quantity:float
    cash_at_decision:float
    fee_rate_at_decision:float


def freeze_order(sim,instrument_id,observation_id,date,price,action,*,quantity=None,sizing_epsilon=0.):
    """No future event/price is accepted by this decision-time interface."""
    if hasattr(sim,'validate_state'):sim.validate_state()
    symbol_key(instrument_id,getattr(sim,'allowed_symbols',None))
    day=timestamp(date);known=number(price,'price',positive=True)
    if action not in ('BUY','SELL'):raise TradingValidationError('invalid_direction','Frozen orders require BUY or SELL.')
    if quantity is None:
        if action=='BUY':
            epsilon=number(sizing_epsilon,'sizing_epsilon',minimum=0)
            denominator=known+epsilon;finite_calculation(denominator)
            quantity=(sim.cash/(1+sim.transaction_fee_pct)/denominator)/sim.TON_TO_FERESULA
        else:quantity=sim.positions.get(instrument_id,{}).get('volume_ton',0.)
    q=number(quantity,'quantity',positive=True)
    return FrozenOrder(action,instrument_id,observation_id,day,known,q,sim.cash,sim.transaction_fee_pct)


def execute_frozen_order(sim,order,source,*,end_date=None):
    """Resolve precisely one successor; never carry, skip or resize a request."""
    try:
        if not isinstance(order,FrozenOrder):raise TradingValidationError('invalid_order','A frozen decision order is required.')
        validate_order_fields(order.side,order.decision_date,order.instrument_id,order.quantity,order.decision_price,getattr(sim,'allowed_symbols',None))
        source.validate_order(order)
        opportunity=source.execution_after(order.decision_observation_id,order.instrument_id,end_date=end_date)
    except (TradingValidationError,ValueError) as exc:
        return dict(status='REJECTED',code=getattr(exc,'code','invalid_order'),reason=str(exc))
    if opportunity['status']!='available':return dict(opportunity,order=asdict(order))
    if (opportunity['instrument_id']!=order.instrument_id or
            timestamp(opportunity['date'])<=order.decision_date):
        return dict(status='REJECTED',code='instrument_or_chronology_mismatch',reason='Execution must follow the exact instrument decision.',order=asdict(order))
    method=sim.buy if order.side=='BUY' else sim.sell
    outcome=method(opportunity['date'],order.instrument_id,order.quantity,opportunity['price'])
    return dict(outcome,order=asdict(order),execution_observation_id=opportunity['observation_id'],
                execution_date=opportunity['date'],execution_price=opportunity['price'])


def step_ml_signal(sim:ExecutionLedger,symbol,date,price,predicted_return,
                   previous_signal=0,bars_held=0,*,threshold=ML_THRESHOLD,
                   min_hold=MIN_HOLD_BARS,sizing_epsilon=0.,decision_price=None,decision_date=None):
    if hasattr(sim, 'validate_state'):
        sim.validate_state()
    symbol_key(symbol, getattr(sim, 'allowed_symbols', None))
    timestamp(date)
    if decision_date is not None and timestamp(decision_date)>=timestamp(date):
        raise TradingValidationError('invalid_chronology','Historical signal decisions must precede execution.')
    price=number(price,'price',positive=True)
    predicted_return=number(predicted_return,'signal')
    threshold=number(threshold,'threshold',minimum=0)
    number(min_hold,'minimum_hold',minimum=0)
    sizing_epsilon=number(sizing_epsilon,'sizing_epsilon',minimum=0)
    position=sim.positions.get(symbol,{}).get('volume_ton',0.)
    if position>0:bars_held+=1
    if predicted_return>threshold and previous_signal<=0 and position==0:
        affordable_cost=sim.cash/(1+sim.transaction_fee_pct)
        known=price if decision_price is None else number(decision_price,'decision_price',positive=True)
        denominator=known+sizing_epsilon
        finite_calculation(affordable_cost,denominator)
        feresulas=affordable_cost/denominator
        volume=feresulas/sim.TON_TO_FERESULA
        finite_calculation(feresulas,volume)
        if volume>=.1:
            sim.buy(date,symbol,volume_ton=volume,price_per_feresula=price)
            # Preserve B01's observed-signal regime policy (T05 owns redesign).
            # Actual execution/fees/trade counts come only from the account ledger.
            previous_signal=1;bars_held=0
    elif predicted_return<-threshold and previous_signal>=0 and position>0 and bars_held>=min_hold:
        sim.sell(date,symbol,volume_ton=position,price_per_feresula=price)
        previous_signal=-1;bars_held=0
    return previous_signal,bars_held


def run_ml_execution(sim:ExecutionLedger,symbol,prices,dates,returns,*,threshold=ML_THRESHOLD,
                     min_hold=MIN_HOLD_BARS,sizing_epsilon=0.):
    """Existing next-row timing; inputs are already selected prediction vectors."""
    if not len(prices)==len(dates)==len(returns):
        raise TradingValidationError('invalid_execution_vectors','Prices, dates and signals must have identical lengths.')
    # Reject malformed batches before any transaction; no partial prefix caused
    # by a late invalid quote/date or silently fabricated signal.
    for price,date,signal in zip(prices,dates,returns):
        number(price,'price',positive=True)
        timestamp(date)
        number(signal,'signal')
    calendar=[timestamp(date) for date in dates]
    if any(b<=a for a,b in zip(calendar,calendar[1:])):
        raise TradingValidationError('invalid_chronology','Historical execution dates must be strictly increasing.')
    previous=0;held=0
    for i in range(len(prices)-1):
        previous,held=step_ml_signal(sim,symbol,dates[i+1],prices[i+1],returns[i],previous,held,
            threshold=threshold,min_hold=min_hold,sizing_epsilon=sizing_epsilon,
            decision_price=prices[i],decision_date=dates[i])
    return sim


def completed_round_trips(ledger,symbol,*,start_date=None):
    """Report flat-to-flat cycles using authoritative T02 amounts, without mutation.

    Multiple purchases and partial sales share the engine's allocated P&L. Open
    cycles are omitted; legacy rounded ledgers require explicit migration.
    """
    opened=None;result=[]
    for event in ledger:
        if event['symbol']!=symbol:continue
        account=event.get('accounting',{})
        if account.get('schema')!=SCHEMA:
            raise ValueError('Authoritative T02 accounting ledger required; rounded legacy records cannot be reconstructed.')
        if event['action']=='BUY':
            if opened is None:
                opened=dict(buy_date=event['date'],buy_quantity=Fraction(0),sell_quantity=Fraction(0),
                    buy_gross=Fraction(0),sell_gross=Fraction(0),buy_fee=Fraction(0),sell_fee=Fraction(0),net=Fraction(0),
                    unit=amount(account,'conversion_factor'))
            opened['buy_quantity']+=Fraction.from_float(event['volume_ton'])
            opened['buy_gross']+=amount(account,'gross')
            opened['buy_fee']+=amount(account,'fee')
        elif event['action']=='SELL':
            if opened is None:raise ValueError('Expected a matching BUY in this strategy ledger')
            opened['sell_quantity']+=Fraction.from_float(event['volume_ton'])
            opened['sell_gross']+=amount(account,'gross')
            opened['sell_fee']+=amount(account,'fee')
            opened['net']+=amount(account,'realized_pnl')
            if account['quantity_after']!=0:continue
            buy_fee=opened['buy_fee'];sell_fee=opened['sell_fee'];net=opened['net']
            result.append(dict(symbol=symbol,window=start_date if start_date else 'full_contaminated',
                buy_date=opened['buy_date'],sell_date=event['date'],
                buy_price=projection(opened['buy_gross']/opened['buy_quantity']/opened['unit']),
                sell_price=projection(opened['sell_gross']/opened['sell_quantity']/opened['unit']),
                volume_ton=projection(opened['buy_quantity']),gross_pnl=projection(net+buy_fee+sell_fee),
                buy_fee=projection(buy_fee),sell_fee=projection(sell_fee),total_fee=projection(buy_fee+sell_fee),
                net_pnl=projection(net),exact_net_pnl=str(net)))
            result[-1].update(exact_total_fee=str(buy_fee+sell_fee),exact_gross_pnl=str(net+buy_fee+sell_fee))
            opened=None
    return result
