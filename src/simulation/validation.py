"""T01 shared input and exact-reference financial validation.

The conversion factor is the existing binary64 1000/17 constant, not a newly
asserted exchange rule. Fraction tracks exact values of accepted binary64 inputs;
it neither changes existing fee/P&L formulas nor rounds money to cents.
"""
from datetime import date, datetime
from fractions import Fraction
import math
from numbers import Integral, Real

import numpy as np
import pandas as pd

MIN_QUANTITY_TON = .1


class TradingValidationError(ValueError):
    def __init__(self, code, reason):
        super().__init__(reason)
        self.code = code


def number(value, field, *, minimum=None, positive=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TradingValidationError('invalid_' + field, f'{field} must be a finite real number, not bool/text.')
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise TradingValidationError('invalid_' + field, f'{field} cannot be represented as a finite number.') from exc
    if not math.isfinite(result):
        raise TradingValidationError('invalid_' + field, f'{field} must be finite.')
    if isinstance(value, (Integral, Fraction)) and value != Fraction.from_float(result):
        raise TradingValidationError('invalid_' + field, f'{field} loses its requested value in binary64.')
    if (positive and result <= 0) or (minimum is not None and result < minimum):
        raise TradingValidationError('invalid_' + field, f'{field} is outside its permitted range.')
    return result


def fee_rate(value):
    result = number(value, 'fee_rate', minimum=0)
    if result >= 1:
        raise TradingValidationError('invalid_fee_rate', 'fee_rate must be in [0, 1).')
    return result


def symbol_key(value, allowed=None):
    if (not isinstance(value, str) or not value.strip() or value != value.strip()
            or any(ord(c) < 32 or ord(c) == 127 for c in value)):
        raise TradingValidationError('invalid_instrument', 'Instrument must be a nonblank, unmodified text identifier.')
    if allowed is not None and value not in allowed:
        raise TradingValidationError('unknown_instrument', f'Instrument {value!r} is outside the supplied universe.')
    return value


def symbol_universe(values):
    if values is None:
        return None
    if not isinstance(values, (set, frozenset, list, tuple)):
        raise TradingValidationError('invalid_symbol_universe', 'Supply a set/list/tuple of exact instrument identifiers.')
    return frozenset(symbol_key(v) for v in values)


def timestamp(value):
    # Exclude numeric Unix-nanosecond coercion, relative words and arbitrary
    # __str__ implementations. Calendar/chronology redesign remains T07.
    if not isinstance(value, (str, date, datetime, pd.Timestamp, np.datetime64)):
        raise TradingValidationError('invalid_timestamp', 'A known calendar date or ISO timestamp is required.')
    try:
        if isinstance(value, str):
            datetime.fromisoformat(value.replace('Z', '+00:00'))
        parsed = pd.Timestamp(value)
        if pd.isna(parsed):
            raise ValueError('Missing date')
        return parsed.date().isoformat()
    except (ValueError, TypeError, OverflowError) as exc:
        raise TradingValidationError('invalid_timestamp', 'Transaction timestamp is missing or invalid.') from exc


def side(value):
    if not isinstance(value, str) or value not in ('BUY', 'SELL'):
        raise TradingValidationError('invalid_direction', 'Executable orders require BUY or SELL; HOLD submits no order.')
    return value


def finite_calculation(*values):
    if not all(math.isfinite(v) for v in values):
        raise TradingValidationError('calculation_overflow', 'Transaction calculation is nonfinite or overflowing.')


def exact_value(value):
    return Fraction.from_float(float(value))


def affordable_cash(cash, exact_cash, floating_cost, exact_cost):
    """Eight ULPs is a cap on PROVEN arithmetic error, not forgiven debt.

    Reference magnitude=max(abs(cash),abs(floating_cost)); cap=8*ulp(magnitude).
    Both the exact economic balance and displayed binary64 cash must cover the
    exact requested cost. The exact shadow balance prevents accumulated rounded
    cash credits from becoming spendable. No holdings tolerance is used.
    """
    finite_calculation(cash, floating_cost)
    if exact_cost <= 0 or exact_cash < 0:
        raise TradingValidationError('invalid_transaction_value', 'Positive cost and a valid exact cash balance are required.')
    available = min(exact_cash, exact_value(cash))
    if exact_cost > available:
        raise TradingValidationError('insufficient_cash', 'Insufficient cash for the exact requested quantity, including fees.')
    magnitude = max(abs(cash), abs(floating_cost))
    cap = 8 * math.ulp(magnitude)
    residual = floating_cost - cash
    adjustment = 0.
    if residual > 0:
        # Independent exact operands witness that ALL the deficit is arithmetic.
        if (exact_value(floating_cost) - exact_cost < exact_value(floating_cost) - exact_value(cash)
                or exact_value(residual) > exact_value(cap)):
            raise TradingValidationError('insufficient_cash', 'Affordability residual exceeds its justified rounding bound.')
        adjustment = residual
    proposed = 0. if adjustment else cash - floating_cost
    finite_calculation(proposed)
    return proposed, exact_cash - exact_cost, dict(
        cash_rounding_adjustment_etb=adjustment, affordability_reference_magnitude_etb=magnitude,
        affordability_cap_etb=cap, exact_requested_cost=str(exact_cost),
        exact_cash_after=str(exact_cash - exact_cost),
        exact_float_cost_error=str(exact_value(floating_cost) - exact_cost))


def validate_order_fields(action, date_value, symbol, quantity, price, allowed=None):
    action = side(action)
    instrument = symbol_key(symbol, allowed)
    day = timestamp(date_value)
    q = number(quantity, 'quantity', positive=True)
    p = number(price, 'price', positive=True)
    return action, day, instrument, q, p
