"""T04 shared descriptive performance contract (approved conservative policy).

Financial amounts use T02 exact metadata; floats are finite output projections.
ACT/365.25, annual effective Rf=.07. Conventional annualized risk requires
complete uniform actual intervals. Missing prices are never filled/resampled.
No external flows, inferred execution, liquidation fees or credited cash interest.
"""
from decimal import Decimal
from fractions import Fraction
import math
from numbers import Real

import pandas as pd

from src.simulation.validation import timestamp

YEAR_SECONDS = 365.25 * 86400
ANNUAL_RISK_FREE = .07
SCHEMA = 'ecx-performance-v1'
DISPLAY_FIELDS = {
    'final_equity': ('Final Value (ETB)', 1),
    'net_profit': ('Net Profit (ETB)', 1),
    'total_return': ('Total Return (%)', 100),
    'annualized_return': ('Annualized Return (%)', 100),
    'annualized_volatility': ('Annualized Volatility (%)', 100),
    'sharpe_ratio': ('Sharpe Ratio', 1),
    'max_drawdown': ('Max Drawdown (%)', 100),
    'transactions': ('Trades Executed', 1),
    'purchases': ('Successful Purchases', 1),
    'sales': ('Realized Sale Events', 1),
    'rejected_orders': ('Rejected Orders', 1),
    'win_rate': ('Sale-event Win Rate (%)', 100),
    'profit_factor': ('Profit Factor', 1),
    'total_fees': ('Total Fees Paid (ETB)', 1),
}


def amount(value):
    """Preserve accepted exact operands; reject bool, text and nonfinite values."""
    if isinstance(value, bool) or not isinstance(value, (Real, Decimal)):
        raise ValueError('Financial input must be a finite real amount.')
    if isinstance(value, Decimal):
        if not value.is_finite(): raise ValueError('Nonfinite financial input.')
        return Fraction(value)
    if isinstance(value, Fraction): return value
    if not math.isfinite(value): raise ValueError('Nonfinite financial input.')
    return Fraction(value)


def projection(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (OverflowError, ValueError):
        return None


def dated(value):
    if value is None: return None
    timestamp(value)  # Same structural calendar validation as T01, retaining time.
    return pd.Timestamp(value)


def capture_nav(sim, date, marks=None, *, unknown=(), phase='observation', mark_dates=None):
    """Read-only T02 reporting snapshot; an explicit unknown never uses fallback.

    Missing marks in the standalone API retain its gross-entry fallback and are
    labeled stale/fallback. Current T03 consumers pass explicit unknowns instead.
    """
    parsed = dated(date)
    if parsed is None: raise ValueError('Snapshot requires an observed timestamp.')
    marks = {} if marks is None else marks
    sim.validate_state()
    held = {key for key, pos in sim.positions.items() if pos['volume_ton'] > 0}
    provenance = {}
    for key in held:
        asof = None if mark_dates is None else mark_dates.get(key)
        if key in unknown: status = 'unknown'
        elif key not in marks: status = 'entry_quote_fallback'
        elif asof is not None and dated(asof) < parsed: status = 'stale'
        else: status = 'observed'
        if asof is not None and dated(asof) > parsed:
            raise ValueError('Future mark timestamp is not available at NAV observation.')
        provenance[key] = dict(status=status, as_of=None if asof is None else dated(asof).isoformat())
    missing = bool(held.intersection(unknown))
    view = None if missing else sim.accounting_summary(marks)
    market = None if view is None else sum(
        (Fraction(pos['exact_market_value']) for pos in view['positions'].values()), Fraction(0))
    # Missing inventory prices do not make cash, realized P&L or incurred fees unknown.
    return dict(date=parsed, phase=phase, initial_capital=sim.initial_cash,
        cash=sim.cash, exact_cash=str(sim._cash_exact),
        holdings_value=None if market is None else projection(market),
        exact_holdings_value=None if market is None else str(market),
        equity=None if view is None else projection(Fraction(view['exact']['portfolio_equity'])),
        exact_equity=None if view is None else view['exact']['portfolio_equity'],
        public_equity=None if view is None else view['portfolio_equity'],
        public_minus_reference=None if view is None else view['reconciliation_difference_etb'],
        realized_pnl=sim.cumulative_realized_pnl,
        unrealized_pnl=None if view is None else view['unrealized_pnl'],
        cumulative_fees=sim.total_fees_paid,
        exact_realized_pnl=str(sim._realized_exact),
        exact_unrealized_pnl=None if view is None else view['exact']['unrealized_pnl'],
        exact_cumulative_fees=str(sim._fees_exact),
        mark_status='unknown' if missing else ('stale' if any(p['status']!='observed' for p in provenance.values()) else 'observed'),
        mark_provenance=provenance)


def ensure_initial_nav(history, sim, date, *, extra=None):
    """Record a supplied observed start only while the account is still untraded.

    An account already traded before this context cannot acquire a fictitious
    earlier initial timestamp; the metric engine explicitly reports that gap.
    """
    if not history and not sim.trade_history:
        point=capture_nav(sim,date,phase='initial')
        if extra: point.update(extra)
        history.append(point)


def trade_statistics(ledger, *, total_fees=None, outcomes=None):
    """Sale-event statistics from T02, separate from flat-to-flat round trips."""
    from src.simulation.execution import completed_round_trips
    from src.simulation.accounting import SCHEMA as accounting_schema
    ledger = list(ledger)
    sales = []; fees = Fraction(0); purchases = 0
    for row in ledger:
        meta = row.get('accounting')
        if not meta or meta.get('schema') != accounting_schema:
            raise ValueError('Authoritative T02 accounting metadata required.')
        fee = Fraction(meta['fee'])
        if fee<0 or projection(fee) is None or projection(Fraction(meta['realized_pnl'])) is None:
            raise ValueError('Invalid authoritative ledger amount.')
        fees += fee
        if row['action'] == 'BUY': purchases += 1
        elif row['action'] == 'SELL': sales.append(Fraction(meta['realized_pnl']))
        else: raise ValueError('Unknown successful ledger action.')
    if total_fees is not None and amount(total_fees) != fees:
        raise ValueError('Fee total does not reconcile to exact ledger.')
    wins = sum(p > 0 for p in sales); losses = sum(p < 0 for p in sales)
    positive = sum((p for p in sales if p > 0), Fraction(0))
    negative = -sum((p for p in sales if p < 0), Fraction(0))
    trips = []
    for key in sorted({row['symbol'] for row in ledger}):
        trips.extend(completed_round_trips(ledger, key))
    trip_wins = sum(Fraction(row['exact_net_pnl']) > 0 for row in trips)
    rejected = None
    if outcomes is not None:
        outcomes = list(outcomes)
        if any(row.get('status') not in ('EXECUTED', 'REJECTED', 'UNAVAILABLE', 'unavailable') for row in outcomes):
            raise ValueError('Unrecognized order outcome status.')
        rejected = sum(row['status']=='REJECTED' for row in outcomes)
        # The caller asserts this is the COMPLETE attempt audit, not a ledger slice.
        if sum(row['status']=='EXECUTED' for row in outcomes) != len(ledger):
            raise ValueError('Complete order audit does not reconcile to successful ledger.')
    return dict(transactions=len(ledger), purchases=purchases, sales=len(sales),
        rejected_orders=rejected, profitable_sales=wins, losing_sales=losses,
        break_even_sales=len(sales)-wins-losses,
        win_rate=None if not sales else wins/len(sales),
        gross_realized_profits=projection(positive), gross_realized_losses=projection(negative),
        profit_factor=None if negative==0 else projection(positive/negative),
        average_realized_pnl=None if not sales else projection(sum(sales, Fraction(0))/len(sales)),
        realized_pnl=projection(sum(sales, Fraction(0))), total_fees=projection(fees),
        completed_round_trips=len(trips),
        round_trip_win_rate=None if not trips else trip_wins/len(trips))


def round_trip_statistics(trips):
    """Completed-cycle summary, never a reconstruction from rounded display rows."""
    amounts=[];fees=[];gross=[]
    for trip in trips:
        if not all(key in trip for key in ('exact_net_pnl','exact_total_fee','exact_gross_pnl')):
            raise ValueError('Precise completed-trip metadata required.')
        net=Fraction(trip['exact_net_pnl']);fee=Fraction(trip['exact_total_fee']);gain=Fraction(trip['exact_gross_pnl'])
        if net+fee!=gain or fee<0: raise ValueError('Completed-trip P&L does not reconcile.')
        if any(projection(v) is None for v in (net,fee,gain)): raise ValueError('Nonfinite completed-trip result.')
        amounts.append(net);fees.append(fee);gross.append(gain)
    n=len(amounts)
    return dict(completed_round_trips=n,profitable=sum(v>0 for v in amounts),
        losing=sum(v<0 for v in amounts),break_even=sum(v==0 for v in amounts),
        win_rate=None if n==0 else sum(v>0 for v in amounts)/n,
        net_pnl=projection(sum(amounts,Fraction(0))),gross_pnl=projection(sum(gross,Fraction(0))),
        completed_trip_fees=projection(sum(fees,Fraction(0))))


def performance_report(history, initial_capital, *, ledger=(), total_fees=None,
                       outcomes=None, annual_risk_free=ANNUAL_RISK_FREE,
                       context=None, external_flows=()):
    """Pure shared metrics. Nulls have reasons; no interpolation or display rounding.

    An omitted initial point is inserted WITHOUT inventing its timestamp. It
    supplies the known initial peak but cannot establish evaluation duration.
    Explicit invalid numbers/timestamps are errors; None denotes known missing.
    """
    capital = amount(initial_capital)
    if capital < 0: raise ValueError('Negative initial capital.')
    rf = amount(annual_risk_free)
    if rf <= -1: raise ValueError('Annual effective risk-free return must exceed -1.')
    if external_flows: raise ValueError('External cash flows are unsupported.')
    points = [dict(point) for point in history]
    values = []; dates = []
    for point in points:
        raw = point.get('equity')
        value = None if raw is None else amount(raw)
        if value is not None and value < 0: raise ValueError('Negative NAV.')
        if point.get('exact_equity') is not None:
            exact = Fraction(point['exact_equity'])
            if value is None or exact < 0 or projection(exact) is None or projection(exact) != projection(value):
                raise ValueError('Exact NAV and finite projection disagree.')
            value = exact
        values.append(value); dates.append(dated(point.get('date')))
    aware = {date.tzinfo is not None for date in dates if date is not None}
    if len(aware)>1: raise ValueError('Mixed naive and timezone-aware timestamps.')
    if aware=={True}: dates=[None if d is None else d.tz_convert('UTC') for d in dates]
    known_dates = [d for d in dates if d is not None]
    if any(b < a for a,b in zip(known_dates, known_dates[1:])):
        raise ValueError('NAV chronology must be nondecreasing.')
    if context is not None and 'initial_capital' in context and amount(context['initial_capital'])!=capital:
        raise ValueError('Comparison context initial capital disagrees with account.')
    missing_initial = bool(points) and (values[0] != capital or points[0].get('phase')=='post_transaction')
    if missing_initial:
        points.insert(0, dict(equity=projection(capital), date=None, phase='initial_unanchored'))
        values.insert(0, capital); dates.insert(0, None)
    metrics = trade_statistics(ledger, total_fees=total_fees, outcomes=outcomes)
    reasons = {}
    warnings = []
    def put(key, value, reason='numerical_overflow'):
        finite = None if value is None else projection(value)
        metrics[key] = finite
        if finite is None: reasons[key] = reason
    for key,reason in [('win_rate','no_realized_sales'), ('average_realized_pnl','no_realized_sales'),
                       ('profit_factor','no_realized_losses'), ('round_trip_win_rate','no_completed_round_trips'),
                       ('rejected_orders','complete_order_audit_not_supplied')]:
        if metrics[key] is None: reasons[key]=reason
    if metrics['profit_factor'] is None and metrics['losing_sales']:
        reasons['profit_factor']='numerical_overflow'
    for key,value in metrics.items():
        if value is None and key not in reasons: reasons[key]='numerical_overflow'
    end = values[-1] if values else None
    endpoint_reason = 'empty_history' if not values else 'unknown_final_valuation'
    put('final_equity',end,endpoint_reason)
    put('net_profit',None if end is None else end-capital,endpoint_reason)
    put('total_return',None if end is None or capital==0 else end/capital-1,
        'zero_initial_capital' if capital==0 else endpoint_reason)
    duration = None
    if dates and dates[0] is not None and dates[-1] is not None:
        duration=(dates[-1]-dates[0]).total_seconds()/YEAR_SECONDS
    put('elapsed_years',duration,'missing_timestamps')
    cagr_reason = ('zero_initial_capital' if capital==0 else endpoint_reason if end is None
                   else 'missing_timestamps' if duration is None else 'nonpositive_duration')
    cagr = None
    if capital>0 and end is not None and duration is not None and duration>0:
        if end==0: cagr=-1.
        else:
            try:
                growth=end/capital
                change=growth-1
                # log1p preserves tiny exact financial gains near unity; the
                # rational log-ratio path avoids overflowing extreme ratios.
                log_growth=(math.log1p(float(change)) if abs(change)<=Fraction(1,2)
                    else math.log(growth.numerator)-math.log(growth.denominator))
                cagr=math.expm1(log_growth/duration)
                if cagr==-1. and end>0: warnings.append('annualized_return_underflow_to_minus_one')
            except OverflowError: cagr_reason='numerical_overflow'
        if duration<1: warnings.append('short_period_annualized_extrapolation')
    put('annualized_return',cagr,cagr_reason)
    complete = bool(values) and all(v is not None for v in values) and not any(
        p.get('mark_status') in ('unknown','stale','entry_quote_fallback') for p in points)
    dd = [None]*len(values)
    chronology = dict(peak_date=None, trough_date=None, recovery_date=None,
                      recovery_duration_days=None, elapsed_to_end_days=None, recovered=None)
    max_dd = None
    if complete:
        peak=values[0]; peak_i=0; depth=Fraction(0); selected=None
        for i,value in enumerate(values):
            if value>=peak: peak=value; peak_i=i
            dd[i]=None if peak==0 else projection((peak-value)/peak)
            if peak>0 and (selected is None or (peak-value)/peak>depth):
                depth=(peak-value)/peak; selected=(peak_i,i,peak)
        if any(value>0 for value in values): max_dd=depth
        if selected is not None and depth>0:
            p,t,high=selected
            recovery=next((i for i in range(t+1,len(values)) if values[i]>=high),None)
            def iso(i): return None if i is None or dates[i] is None else dates[i].isoformat()
            chronology.update(peak_date=iso(p),trough_date=iso(t),recovery_date=iso(recovery),
                recovered=recovery is not None,
                recovery_duration_days=None if recovery is None or dates[p] is None or dates[recovery] is None
                    else (dates[recovery]-dates[p]).total_seconds()/86400,
                elapsed_to_end_days=None if dates[p] is None or dates[-1] is None
                    else (dates[-1]-dates[p]).total_seconds()/86400)
    put('max_drawdown',max_dd,'incomplete_or_stale_valuation_path' if not complete else 'no_positive_peak')
    if not complete and points: warnings.append('incomplete_or_stale_valuation_path')
    if missing_initial: warnings.append('initial_nav_timestamp_not_supplied')
    risk_reason = 'insufficient_observations'
    volatility = sharpe = None
    n = len(values)-1
    if not complete: risk_reason='incomplete_or_stale_valuation_path'
    elif any(d is None for d in dates): risk_reason='missing_timestamps'
    elif n>=2:
        intervals=[(b-a).value for a,b in zip(dates,dates[1:])]
        if any(d<=0 for d in intervals): risk_reason='nonpositive_interval'
        elif len(set(intervals))!=1: risk_reason='irregular_intervals'
        elif any(v<=0 for v in values[:-1]): risk_reason='zero_return_denominator'
        else:
            d=intervals[0]/1e9/YEAR_SECONDS
            returns=[b/a-1 for a,b in zip(values,values[1:])]
            mean=sum(returns,Fraction(0))/n
            variance=sum(((r-mean)**2 for r in returns),Fraction(0))/(n-1)
            try:
                sigma=math.sqrt(float(variance))
                if variance==0:
                    volatility=0.;risk_reason='zero_volatility'
                elif sigma==0: risk_reason='numerical_underflow'
                else:
                    volatility=sigma/math.sqrt(d)
                    rf_interval=math.expm1(math.log1p(float(rf))*d)
                    sharpe=(float(mean)-rf_interval)/(sigma*math.sqrt(d))
            except (OverflowError,ValueError,ZeroDivisionError): risk_reason='numerical_overflow'
    put('annualized_volatility',volatility,risk_reason)
    put('sharpe_ratio',sharpe,risk_reason)
    if n>=2: warnings.append('descriptive_risk_independence_and_stationarity_not_verified')
    intervals_seconds=[None if a is None or b is None else (b-a).total_seconds()
        for a,b in zip(dates,dates[1:])]
    uniform_interval=(intervals_seconds[0] if intervals_seconds and all(d is not None and d>0 for d in intervals_seconds)
        and len(set(intervals_seconds))==1 else None)
    return dict(schema=SCHEMA,metrics=metrics,unavailable=reasons,warnings=warnings,
        drawdown=dict(values=dd,**chronology),context={} if context is None else dict(context),
        metadata=dict(year_convention='ACT/365.25',annual_risk_free=float(rf),risk_method='uniform_actual_intervals_only',
            variance_ddof=1,minimum_returns=2,observations=len(values),initial_nav_inserted_undated=missing_initial,
            observation_intervals_seconds=intervals_seconds,uniform_interval_seconds=uniform_interval,
            evaluation_start=None if not dates or dates[0] is None else dates[0].isoformat(),
            evaluation_end=None if not dates or dates[-1] is None else dates[-1].isoformat(),
            missing_valuations=sum(v is None for v in values),drawdown_sign='positive_loss',
            win_rate_denominator='all_successful_realized_sale_events_including_break_even',
            fees='incurred_once_in_T02_equity_no_hypothetical_exit_cost',external_cash_flows='unsupported'))


def display_metrics(report):
    """Unrounded numeric display adapter; callers format finite values or null."""
    result={}
    for key,(label,scale) in DISPLAY_FIELDS.items():
        value=report['metrics'][key]
        result[label]=None if value is None else projection(amount(value)*scale)
    return result


def report_from_values(values, initial_capital, sim, *, outcomes=None, context=None):
    """Legacy wrapper adapter. Dated frames preserve exact snapshot metadata."""
    sim.validate_state()
    if amount(initial_capital)!=amount(sim.initial_cash):
        raise ValueError('Initial capital disagrees with authoritative account.')
    if isinstance(values,pd.DataFrame):
        points=values.to_dict('records')
        for point in points:
            # Pandas serializes explicit None equity as NaN. Only an explicit
            # unknown marker permits restoring that missing-value representation;
            # a supposedly observed NaN/Inf remains invalid financial input.
            if point.get('mark_status')=='unknown' and pd.isna(point.get('equity')):
                point['equity']=None
            for key in ('date','exact_equity'):
                if key in point and pd.isna(point[key]): point[key]=None
    elif isinstance(values,pd.Series):
        dates=values.index if isinstance(values.index,pd.DatetimeIndex) else [None]*len(values)
        points=[dict(date=date,equity=None if pd.isna(v) else v) for date,v in zip(dates,values)]
    else: points=list(values)
    return performance_report(points,initial_capital,ledger=sim.trade_history,
        total_fees=sim._fees_exact,outcomes=outcomes,context=context)


def compare_performance(strategy,benchmark):
    """Descriptive differences only for explicit, compatible, executed contexts."""
    keys=('initial_capital','instrument_id','start','end','observation_dates','valuation_convention','fee_rate','return_definition')
    a=strategy['context']; b=benchmark['context']
    reason=None
    if b.get('execution_status')!='executed': reason='benchmark_not_executed'
    elif any(key not in a or key not in b for key in keys): reason='incomplete_comparison_context'
    elif any(a[key]!=b[key] for key in keys): reason='incompatible_comparison_context'
    elif any(strategy['metrics'][key] is None or benchmark['metrics'][key] is None
             for key in ('total_return','net_profit','final_equity')): reason='unavailable_comparison_metric'
    if reason: return dict(status='unavailable',reason=reason,return_difference_pp=None,net_profit_difference_etb=None,relative_terminal_wealth=None)
    s=strategy['metrics']; t=benchmark['metrics']
    values=dict(return_difference_pp=projection((amount(s['total_return'])-amount(t['total_return']))*100),
        net_profit_difference_etb=projection(amount(s['net_profit'])-amount(t['net_profit'])),
        relative_terminal_wealth=None if t['final_equity']<=0 else projection(amount(s['final_equity'])/amount(t['final_equity'])-1))
    unavailable={} if values['relative_terminal_wealth'] is not None else {'relative_terminal_wealth':'nonpositive_benchmark_equity'}
    return dict(status='available' if not unavailable else 'partial',reason=None,unavailable=unavailable,**values)
