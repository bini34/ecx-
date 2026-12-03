"""
ECX Coffee Trading Simulation & Backtesting Engine
Provides paper-trading account management, ECX order execution,
and quantitative algorithmic strategy backtesting.
"""

import os
import hashlib
import json
from fractions import Fraction
import pandas as pd
import numpy as np
from src.models.prediction_availability import PredictionUnavailable,ridge_prices_from_configured_store
from src.paths import PATHS,require_file
from src.contracts import SimulationResult,PredictionResult
from src.simulation.execution import step_ml_signal,MIN_HOLD_BARS
from src.config import INITIAL_CAPITAL,TRANSACTION_FEE_PCT,ML_THRESHOLD
from src.simulation import accounting
from src.simulation.validation import (
    MIN_QUANTITY_TON, TradingValidationError, number, fee_rate, symbol_key,
    symbol_universe, timestamp, finite_calculation, exact_value,
    affordable_cash, validate_order_fields, side,
)

_DEFAULT_FEATURE_SOURCE=object()


class ECXTradingSimulator:
    """
    Simulates trading operations on the Ethiopia Commodity Exchange (ECX).
    Accounts for lot sizing (Tons & Feresulas) and exchange transaction fees.
    """
    KG_PER_FERESULA = 17.0
    TON_TO_FERESULA = 1000.0 / 17.0 # ~58.8235 feresulas per ton

    def __init__(self, initial_cash: float = INITIAL_CAPITAL, transaction_fee_pct: float = TRANSACTION_FEE_PCT,
                 *, allowed_symbols=None):
        capital = number(initial_cash, 'initial_capital', minimum=0)
        rate = fee_rate(transaction_fee_pct)
        universe = symbol_universe(allowed_symbols)
        # Validate first, including on explicit reinitialization of an account.
        state = dict(initial_cash=capital, cash=capital,
            transaction_fee_pct=rate, positions={}, trade_history=[], equity_curve=[],
            execution_audit=[],
            allowed_symbols=universe, _cash_exact=exact_value(capital),
            _fees_exact=Fraction(0), _realized_exact=Fraction(0),
            _cash_snapshot=capital, _history_length=0)
        state['_expected_book'] = self._book_signature(state)
        object.__setattr__(self, '__dict__', state)

    @staticmethod
    def _book_signature(state):
        book = {key: state[key] for key in ('positions', 'trade_history', 'execution_audit')}
        book['exact_cash'] = str(state['_cash_exact'])
        book['exact_fees'] = str(state['_fees_exact'])
        book['exact_realized'] = str(state['_realized_exact'])
        return hashlib.sha256(json.dumps(book, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def validate_state(self):
        """Fail explicitly on invalid state; never repair an account silently."""
        try:
            number(self.initial_cash, 'initial_capital', minimum=0)
            cash = number(self.cash, 'cash', minimum=0)
            fee_rate(self.transaction_fee_pct)
            number(self.TON_TO_FERESULA, 'conversion', positive=True)
            if (cash != self._cash_snapshot or not isinstance(self._cash_exact, Fraction)
                    or self._cash_exact < 0 or type(self.positions) is not dict
                    or type(self.trade_history) is not list or type(self.equity_curve) is not list
                    or type(self.execution_audit) is not list
                    or type(self._history_length) is not int
                    or len(self.trade_history) != self._history_length
                    or len(self.execution_audit) != self._history_length):
                raise ValueError('Cash/history or exact-reference state is inconsistent.')
            if self.allowed_symbols is not None and not isinstance(self.allowed_symbols, frozenset):
                raise ValueError('Invalid instrument universe')
            for instrument, position in self.positions.items():
                symbol_key(instrument, self.allowed_symbols)
                if type(position) is not dict:
                    raise ValueError('Invalid position')
                q = number(position['volume_ton'], 'holding', minimum=0)
                number(position['avg_price_per_feresula'], 'cost_basis', minimum=0, positive=q > 0)
            for record in self.trade_history:
                if type(record) is not dict:
                    raise ValueError('Invalid ledger')
                side(record['action'])
                timestamp(record['date'])
                symbol_key(record['symbol'], self.allowed_symbols)
                # Rounded display fields may be zero for tiny positive inputs;
                # they are never reused as an execution quote or quantity.
                for field in ('volume_ton', 'price_feresula', 'trade_value', 'fee', 'cash_balance'):
                    number(record[field], 'ledger_' + field, minimum=0)
                if 'realized_pnl' in record:
                    number(record['realized_pnl'], 'realized_pnl')
            for point in self.equity_curve:
                if isinstance(point, dict):
                    for key in ('equity', 'cash', 'valuation', 'price'):
                        if key in point:
                            number(point[key], 'portfolio_history', minimum=0)
                else:
                    number(point, 'portfolio_history', minimum=0)
            accounting.validate(vars(self), self.TON_TO_FERESULA)
            if self._book_signature(vars(self)) != self._expected_book:
                raise ValueError('Position/ledger/exact-cash book changed outside a committed transaction.')
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
            raise TradingValidationError('invalid_state', f'Account state is invalid; reset explicitly: {exc}') from exc

    def get_portfolio_valuation(self, current_prices: dict) -> float:
        """Existing cash + marked inventory formula, with explicit validation."""
        self.validate_state()
        if not isinstance(current_prices, dict):
            raise TradingValidationError('invalid_marks', 'A price mapping is required.')
        inventory_value = 0.0
        for symbol, pos in self.positions.items():
            if pos['volume_ton'] > 0:
                price_per_fer = number(current_prices.get(symbol, pos['avg_price_per_feresula']), 'mark_price', positive=True)
                feresulas = pos['volume_ton'] * self.TON_TO_FERESULA
                inventory_value += feresulas * price_per_fer
                finite_calculation(feresulas, inventory_value)
        value = self.cash + inventory_value
        finite_calculation(value)
        return value

    @property
    def total_fees_paid(self):
        self.validate_state()
        return accounting.projection(self._fees_exact)

    @property
    def cumulative_realized_pnl(self):
        self.validate_state()
        return accounting.projection(self._realized_exact)

    def accounting_summary(self, current_prices):
        return accounting.summary(vars(self), self.TON_TO_FERESULA, current_prices,
                                  self.get_portfolio_valuation(current_prices))

    def _build_trade_record(self, day, action, symbol, quantity, price, gross, fee, cash, pnl=None):
        record = dict(date=day, action=action, symbol=symbol, volume_ton=quantity,
            price_feresula=price, trade_value=gross, fee=fee)
        if pnl is not None:
            record['realized_pnl'] = pnl
        record['cash_balance'] = cash
        return record

    def _prepare_transaction(self, action, date, symbol, quantity, price):
        self.validate_state()
        action, day, symbol, quantity, price = validate_order_fields(
            action, date, symbol, quantity, price, self.allowed_symbols)
        current = self.positions.get(symbol, {})
        held = current.get('volume_ton', 0.)
        if action == 'BUY' and quantity < MIN_QUANTITY_TON:
            raise TradingValidationError('minimum_quantity', 'Minimum BUY quantity is 0.1 tons (simulator rule).')
        if action == 'SELL':
            if quantity > held:
                raise TradingValidationError('insufficient_holdings', 'Insufficient exact-instrument holdings; no oversell is permitted.')
            if quantity < MIN_QUANTITY_TON and quantity != held:
                raise TradingValidationError('minimum_quantity', 'Minimum partial SELL is 0.1 tons; exact smaller liquidation is allowed.')
        feresulas = quantity * self.TON_TO_FERESULA
        gross = feresulas * price
        fee = gross * self.transaction_fee_pct
        finite_calculation(feresulas, gross, fee)
        if gross <= 0:
            raise TradingValidationError('invalid_transaction_value', 'Transaction value underflowed or is not positive.')
        exact_gross = exact_value(quantity) * exact_value(self.TON_TO_FERESULA) * exact_value(price)
        exact_fee = exact_gross * exact_value(self.transaction_fee_pct)
        pnl = None
        if action == 'BUY':
            required = gross + fee
            cash, exact_cash, numerical = affordable_cash(self.cash, self._cash_exact, required, exact_gross + exact_fee)
            new_volume = held + quantity
            if new_volume == held:
                raise TradingValidationError('calculation_precision', 'Requested quantity cannot change the represented holding.')
            weighted_old = held * current.get('avg_price_per_feresula', 0.)
            weighted_new = quantity * price
            weighted_total = weighted_old + weighted_new
            finite_calculation(new_volume, weighted_old, weighted_new, weighted_total)
            new_average = weighted_total / new_volume
            finite_calculation(new_average)
        else:
            net_proceeds = gross - fee
            cash = self.cash + net_proceeds
            finite_calculation(net_proceeds, cash)
            if net_proceeds <= 0:
                raise TradingValidationError('invalid_transaction_value', 'Net proceeds underflowed or are not positive.')
            exact_cash = self._cash_exact + exact_gross - exact_fee
            new_volume = held - quantity  # no min(), epsilon waiver or dust erasure
            if new_volume == held:
                raise TradingValidationError('calculation_precision', 'Requested quantity cannot change the represented holding.')
            new_average = current['avg_price_per_feresula']
            numerical = dict(cash_rounding_adjustment_etb=0., exact_cash_after=str(exact_cash),
                             exact_net_proceeds=str(exact_gross - exact_fee))
        position, allocated, allocated_entry, exact_pnl = accounting.position_after(
            current, action, quantity, new_volume, new_average, self.TON_TO_FERESULA, exact_gross, exact_fee)
        fees_total = self._fees_exact + exact_fee
        realized_total = self._realized_exact + exact_pnl
        accounting.projection(fees_total); accounting.projection(realized_total)
        pnl = accounting.projection(exact_pnl) if action == 'SELL' else None
        record = self._build_trade_record(day, action, symbol, quantity, price, gross, fee, cash, pnl)
        record.update(acquisition_cost=accounting.projection(exact_gross+exact_fee) if action=='BUY' else 0.,
            net_proceeds=accounting.projection(exact_gross-exact_fee) if action=='SELL' else 0.,
            allocated_cost_basis=accounting.projection(allocated),allocated_entry_fee=accounting.projection(allocated_entry))
        record['accounting'] = dict(schema=accounting.SCHEMA,
            conversion_factor=str(exact_value(self.TON_TO_FERESULA)),fee_rate=str(exact_value(self.transaction_fee_pct)),
            gross=str(exact_gross), fee=str(exact_fee),
            allocated_cost_basis=str(allocated), allocated_entry_fee=str(allocated_entry),
            realized_pnl=str(exact_pnl), cumulative_realized=str(realized_total), cumulative_fees=str(fees_total),
            cash_before=str(self._cash_exact), cash_after=str(exact_cash), position_after=dict(position),
            quantity_before=held, quantity_after=new_volume,
            holding_representation_error=str(exact_value(new_volume)-exact_value(held)
                -(exact_value(quantity) if action=='BUY' else -exact_value(quantity))))
        positions = {key: dict(value) for key, value in self.positions.items()}
        positions[symbol] = position
        proposed = dict(vars(self), cash=cash, positions=positions,
            trade_history=self.trade_history + [record], _cash_exact=exact_cash,
            _cash_snapshot=cash, _history_length=len(self.trade_history) + 1,
            _fees_exact=fees_total, _realized_exact=realized_total)
        numerical['floating_cash_minus_exact_cash'] = str(exact_value(cash) - exact_cash)
        numerical.update(unrounded_gross_etb=gross, unrounded_fee_etb=fee,
                         exact_gross_etb=str(exact_gross), exact_fee_etb=str(exact_fee))
        record['accounting']['cash_rounding_adjustment_etb'] = numerical['cash_rounding_adjustment_etb']
        record['accounting']['floating_cash_minus_exact_cash'] = numerical['floating_cash_minus_exact_cash']
        outcome = dict(status='EXECUTED', code=None, details=record,
            context=dict(action=action, symbol=symbol, date=day, requested_quantity_ton=quantity,
                         executed_quantity_ton=quantity, price_per_feresula=price), numerical=numerical)
        proposed['execution_audit'] = self.execution_audit + [dict(context=dict(outcome['context']), numerical=dict(numerical))]
        proposed['_expected_book'] = self._book_signature(proposed)
        accounting.validate(proposed, self.TON_TO_FERESULA)
        return proposed, outcome

    def _commit_transaction(self, proposed):
        # One state-pointer replacement; all old nested book objects are intact.
        object.__setattr__(self, '__dict__', proposed)

    def _execute_transaction(self, action, date, symbol, quantity, price, *, preview=False):
        original = vars(self)
        try:
            proposed, outcome = self._prepare_transaction(action, date, symbol, quantity, price)
            if preview:
                outcome['status'] = 'VALIDATED'
                outcome['context']['validated_quantity_ton'] = outcome['context'].pop('executed_quantity_ton')
            else:
                self._commit_transaction(proposed)
            return outcome
        except Exception as exc:
            object.__setattr__(self, '__dict__', original)
            return dict(status='REJECTED', code=exc.code if isinstance(exc, TradingValidationError) else 'execution_failure',
                reason=str(exc) if isinstance(exc, TradingValidationError) else 'Transaction preparation/commit failed; account is unchanged.',
                context=dict(action=action, symbol=symbol, date=date, requested_quantity_ton=quantity))

    def preview_order(self, action, date, symbol, volume_ton, price_per_feresula):
        """Same validated preparation as execution, without mutation or reservation."""
        return self._execute_transaction(action, date, symbol, volume_ton, price_per_feresula, preview=True)

    def buy(self, date, symbol: str, volume_ton: float, price_per_feresula: float) -> dict:
        return self._execute_transaction('BUY', date, symbol, volume_ton, price_per_feresula)

    def sell(self, date, symbol: str, volume_ton: float, price_per_feresula: float) -> dict:
        return self._execute_transaction('SELL', date, symbol, volume_ton, price_per_feresula)


def get_ml_predictions_for_symbol(sub: pd.DataFrame, ridge=None, meta=None,*,artifact_store=None,trust=None,dataset=None,inference_service=None) -> pd.Series:
    """Explicitly approved M05 Ridge only; no loading legacy weights or fallback.

    Current app/research consumers have no approved production configuration and
    therefore fail explicitly. P02/B02 own their full feature/store migration.
    """
    if ridge is not None or meta is not None:
        raise PredictionUnavailable('incompatible_legacy_model','Forecast unavailable: legacy estimator/encoder inputs are incompatible.')
    if inference_service is not None:
        from src.models.inference import prediction_series
        if getattr(inference_service,'family',None)!='ridge':
            raise PredictionUnavailable('incompatible_model','Forecast unavailable: this strategy explicitly requires Ridge; no model substitution.')
        return prediction_series(sub,inference_service.model_id,inference_service)
    return ridge_prices_from_configured_store(sub,artifact_store=artifact_store,trust=trust,dataset=dataset)


def slice_replay_data_no_lookahead(window_df: pd.DataFrame, t: int) -> pd.DataFrame:
    """Return rows 0..t strictly; assert no future rows beyond index t exist."""
    assert 0 <= t < len(window_df), f"Replay index t={t} out of range [0, {len(window_df) - 1}]"
    visible = window_df.iloc[: t + 1].copy()
    assert len(visible) == t + 1, "Look-ahead violation: unexpected visible slice length"
    assert int(visible.index.max()) <= t, "Look-ahead violation: slice includes rows after t"
    return visible


def compute_ridge_signal_up_to_t(window_df: pd.DataFrame, t: int, ridge=None, meta=None,*,artifact_store=None,trust=None,dataset=None,inference_service=None) -> PredictionResult:
    """Compute Ridge model next-step signal using strictly rows 0..t."""
    if window_df is None or window_df.empty:
        return dict(PredictionUnavailable('missing_instrument','Forecast unavailable: no observations for the requested instrument.').result(),curr_price=None)
    visible = slice_replay_data_no_lookahead(window_df, t)
    raw_current=visible.iloc[-1].get('closing_price_birr')
    curr_price=float(raw_current) if isinstance(raw_current,(int,float,np.number)) and np.isfinite(raw_current) and raw_current>0 else None
    details={}
    try:
        if window_df.attrs.get('t03_observation_contract')=='exact-instrument-immediate-next-v1':
            from src.simulation.backtest_data import predict_at_observation
            if inference_service is not None and getattr(inference_service,'family',None)!='ridge':
                raise PredictionUnavailable('incompatible_model','Forecast unavailable: this strategy explicitly requires Ridge.')
            current=visible.iloc[[-1]].copy()
            current['symbol']=current['coffee_symbol']
            details=predict_at_observation(current,namespace=window_df.attrs['namespace'],
                dataset_contract=window_df.attrs['dataset_contract'],service=inference_service,
                model_id=None if inference_service is None else inference_service.model_id)
            if details['status']!='available':return dict(details,curr_price=curr_price)
            preds=pd.Series([details['pred_price']])
        elif inference_service is not None:
            from src.models.inference import forecast_observation
            if getattr(inference_service,'family',None)!='ridge':
                raise PredictionUnavailable('incompatible_model','Forecast unavailable: this strategy explicitly requires Ridge.')
            details=forecast_observation(visible.iloc[[-1]],inference_service.model_id,inference_service)
            if details['status']!='available':return dict(details,curr_price=curr_price)
            preds=pd.Series([details['pred_price']])
        else:
            preds = get_ml_predictions_for_symbol(visible.iloc[[-1]],ridge=ridge,meta=meta,
                artifact_store=artifact_store,trust=trust,dataset=dataset)
        if curr_price is None or len(preds)!=1 or not np.isfinite(preds.iloc[0]) or preds.iloc[0]<=0:
            raise PredictionUnavailable('invalid_model_output','Forecast unavailable: model output or current price is invalid.')
        pred_price=float(preds.iloc[0]);pred_return=(pred_price-curr_price)/curr_price
        if not np.isfinite(pred_return):raise PredictionUnavailable('invalid_model_output','Forecast unavailable: predicted return is invalid.')
    except PredictionUnavailable as exc:
        return dict(exc.result(),curr_price=curr_price)
    if pred_return > 0.01:
        signal = 'BUY'
    elif pred_return < -0.01:
        signal = 'SELL'
    else:
        signal = 'HOLD'
    return {
        **details,
        'status':'available','code':None,'reason':None,'confidence':None,'prediction_interval':None,
        'pred_price': pred_price,
        'pred_return': pred_return,
        'signal': signal,
        'curr_price': curr_price,
    }


def step_replay_bar(
    window_df: pd.DataFrame,
    sim: ECXTradingSimulator,
    pending_orders: list,
    active_brackets: dict,
    equity_history: list,
    fill_markers: list,
    current_t: int,
    symbol: str,
) -> dict:
    """
    Advance market replay from step current_t to next_t = current_t + 1.
    Pending MARKET/LIMIT orders submitted at <= current_t are evaluated at row next_t.
    Active protective stop-loss / take-profit brackets trigger on rows strictly after entry.
    """
    next_t = current_t + 1
    assert next_t < len(window_df), f"Cannot advance past final bar (t={current_t})"
    next_row = window_df.iloc[next_t]
    exec_date = next_row['trade_date']
    exec_price = next_row['closing_price_birr']
    try:
        if (type(pending_orders) is not list or type(active_brackets) is not dict
                or type(equity_history) is not list or type(fill_markers) is not list):
            raise TradingValidationError('invalid_execution_state', 'Replay execution collections are invalid.')
        sim.validate_state()
        symbol_key(symbol, sim.allowed_symbols)
        if 'symbol' in next_row and next_row['symbol'] != symbol:
            raise TradingValidationError('instrument_mismatch', 'Execution row belongs to another instrument.')
        if (window_df.attrs.get('t03_observation_contract')=='exact-instrument-immediate-next-v1'
                and next_row.get('instrument_id')!=symbol):
            raise TradingValidationError('instrument_mismatch','Execution instrument identity differs from the selected cohort.')
        timestamp(exec_date)
        if pd.isna(exec_price) and window_df.attrs.get('t03_observation_contract')=='exact-instrument-immediate-next-v1':
            # A validated unknown observation is retained, not an invalid-input
            # coercion. Consume unsuccessful immediate orders without a fill.
            events=[dict(status='REJECTED',code='missing_execution_price',reason='Immediate observation price unknown; no skipping or carry-forward.',
                tag=o.get('order_type','INPUT')) for o in pending_orders if isinstance(o,dict) and o.get('status')=='PENDING']
            valuation=sim.cash if all(p['volume_ton']==0 for p in sim.positions.values()) else None
            from src.simulation.performance import capture_nav,ensure_initial_nav
            ensure_initial_nav(equity_history,sim,window_df.iloc[current_t]['trade_date'],extra=dict(bar_idx=current_t,price=None))
            equity_history.append(dict(capture_nav(sim,exec_date,unknown={symbol}),bar_idx=next_t,price=None))
            return dict(next_t=next_t,pending_orders=[],events=events,valuation=valuation)
        exec_price = number(exec_price, 'price', positive=True)
        bracket = active_brackets.get(symbol)
        if bracket is not None:
            if (type(bracket) is not dict or type(bracket.get('entry_bar')) is not int
                    or bracket['entry_bar'] < 0):
                raise TradingValidationError('invalid_execution_state', 'Protective bracket state is invalid.')
            for field in ('stop_loss', 'take_profit'):
                if bracket.get(field) is not None:
                    number(bracket[field], field, minimum=0)
    except TradingValidationError as exc:
        return dict(next_t=current_t, pending_orders=pending_orders, valuation=None,
                    events=[dict(status='REJECTED', code=exc.code, reason=str(exc), tag='INPUT')])

    remaining_orders = []
    events = []
    from src.simulation.performance import capture_nav,ensure_initial_nav
    ensure_initial_nav(equity_history,sim,window_df.iloc[current_t]['trade_date'],extra=dict(bar_idx=current_t,price=None))

    for order in pending_orders:
        if type(order) is not dict:
            events.append(dict(status='REJECTED', code='invalid_order', reason='Pending order must be a mapping.', tag='INPUT'))
            continue
        if order.get('status') != 'PENDING':
            continue
        try:
            action, _, _, vol, _ = validate_order_fields(order.get('side'), exec_date,
                order.get('symbol'), order.get('volume_ton'), exec_price, sim.allowed_symbols)
            if order['symbol'] != symbol:
                raise TradingValidationError('instrument_mismatch', 'Pending order belongs to another instrument; no substitution.')
            otype = order.get('order_type')
            if otype not in ('MARKET', 'LIMIT'):
                raise TradingValidationError('invalid_order_type', 'Only MARKET or LIMIT orders are supported.')
            lmt = order.get('limit_price')
            if lmt is not None:
                lmt = number(lmt, 'limit_price', positive=True)
            if otype == 'LIMIT' and lmt is None:
                raise TradingValidationError('invalid_limit_price', 'A LIMIT order requires a positive finite limit.')
            for field in ('stop_loss', 'take_profit'):
                if order.get(field) is not None:
                    number(order[field], field, minimum=0)
        except TradingValidationError as exc:
            events.append(dict(status='REJECTED', code=exc.code, reason=str(exc), tag=order.get('order_type'),
                               context=dict(symbol=order.get('symbol'), action=order.get('side'))))
            continue

        should_fill = (
            otype == 'MARKET'
            or (otype == 'LIMIT' and action == 'BUY' and lmt is not None and exec_price <= lmt)
            or (otype == 'LIMIT' and action == 'SELL' and lmt is not None and exec_price >= lmt)
        )
        if not should_fill:
            remaining_orders.append(order)
            continue

        if action == 'BUY':
            res = sim.buy(exec_date, symbol, volume_ton=vol, price_per_feresula=exec_price)
            if res['status'] == 'EXECUTED':
                details = res['details']
                fill_markers.append({
                    'bar_idx': next_t,
                    'date': exec_date,
                    'action': 'BUY',
                    'price': exec_price,
                    'volume_ton': details['volume_ton'],
                    'tag': otype,
                })
                sl = order.get('stop_loss')
                tp = order.get('take_profit')
                if (sl is not None and sl > 0) or (tp is not None and tp > 0):
                    active_brackets[symbol] = {
                        'stop_loss': sl if (sl is not None and sl > 0) else None,
                        'take_profit': tp if (tp is not None and tp > 0) else None,
                        'entry_bar': next_t,
                    }
                events.append({'status': 'EXECUTED', 'tag': otype, 'details': details})
            else:
                events.append({'status': 'REJECTED', 'tag': otype, 'reason': res.get('reason', 'Rejected'),
                               'code': res.get('code'), 'context': res.get('context')})
        else:
            res = sim.sell(exec_date, symbol, volume_ton=vol, price_per_feresula=exec_price)
            if res['status'] == 'EXECUTED':
                details = res['details']
                fill_markers.append({
                    'bar_idx': next_t,
                    'date': exec_date,
                    'action': 'SELL',
                    'price': exec_price,
                    'volume_ton': details['volume_ton'],
                    'tag': otype,
                })
                if sim.positions.get(symbol, {}).get('volume_ton', 0.0) == 0:
                    active_brackets.pop(symbol, None)
                events.append({'status': 'EXECUTED', 'tag': otype, 'details': details})
            else:
                events.append({'status': 'REJECTED', 'tag': otype, 'reason': res.get('reason', 'Rejected'),
                               'code': res.get('code'), 'context': res.get('context')})

    # Evaluate resting SL/TP brackets only on bars strictly after the entry fill bar
    held_vol = sim.positions.get(symbol, {}).get('volume_ton', 0.0)
    bracket = active_brackets.get(symbol)
    if bracket is not None and held_vol > 0 and next_t > bracket['entry_bar']:
        sl = bracket.get('stop_loss')
        tp = bracket.get('take_profit')
        trigger_tag = None
        if sl is not None and exec_price <= sl:
            trigger_tag = 'STOP_LOSS'
        elif tp is not None and exec_price >= tp:
            trigger_tag = 'TAKE_PROFIT'

        if trigger_tag is not None:
            res = sim.sell(exec_date, symbol, volume_ton=held_vol, price_per_feresula=exec_price)
            if res['status'] == 'EXECUTED':
                details = res['details']
                fill_markers.append({
                    'bar_idx': next_t,
                    'date': exec_date,
                    'action': 'SELL',
                    'price': exec_price,
                    'volume_ton': details['volume_ton'],
                    'tag': trigger_tag,
                })
                active_brackets.pop(symbol, None)
                events.append({'status': 'EXECUTED', 'tag': trigger_tag, 'details': details})

    val = sim.get_portfolio_valuation({symbol: exec_price})
    equity_history.append(dict(capture_nav(sim,exec_date,{symbol:exec_price}),
                               bar_idx=next_t,price=exec_price))

    return {
        'next_t': next_t,
        'pending_orders': remaining_orders,
        'events': events,
        'valuation': val,
    }


def compute_equity_metrics(equity_values, initial_capital, sim_obj):
    """T04 compatibility adapter; no rounding, filling or competing formulas."""
    from src.simulation.performance import report_from_values, display_metrics
    return display_metrics(report_from_values(equity_values, initial_capital, sim_obj))


def get_strategy_stats(series, initial, sim_obj):
    """Use the same approved shared performance contract as replay/reporting."""
    return compute_equity_metrics(series, initial, sim_obj)


def backtest_strategies(df=None, target_symbol='LWSD2', initial_capital=INITIAL_CAPITAL,
                        ml_threshold=ML_THRESHOLD, start_date='2025-01-01', *,
                        feature_path=_DEFAULT_FEATURE_SOURCE, inference_service=None,
                        instrument_id=None, model_id=None, execute=False, end_date=None,sizing_epsilon=1e-9):
    """T03 explicit D06 preparation; execution requires an explicit synthetic source.

    No legacy feature override, implicit model choice or real ECX strategy rerun.
    See reports/validation/T03/APPROVAL.md for decision-price frozen quantities
    and the fixed-50-ton benchmark's immediate-next-observation execution.
    """
    from src.simulation.backtest_runner import backtest,unavailable_result
    if feature_path is not _DEFAULT_FEATURE_SOURCE and feature_path is not None:
        return unavailable_result('incompatible_source','Legacy feature CSV overrides are not supported; select a manifest-backed D06 source.',start_date)
    return backtest(df,instrument_id if instrument_id is not None else target_symbol,
        initial_capital=initial_capital,ml_threshold=ml_threshold,start_date=start_date,
        end_date=end_date,inference_service=inference_service,model_id=model_id,execute=execute,sizing_epsilon=sizing_epsilon)


if __name__ == '__main__':
    from src.simulation.backtest_data import BacktestSource
    source=BacktestSource.from_d06()
    print('Validated D06 preparation only. Select an exact instrument from:')
    print(source.instruments().to_string(index=False))
    print('Real ECX strategy execution remains deferred to T06.')
