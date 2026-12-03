"""
Historical per-trade report helpers, now using causal synthetic-validation
execution and authoritative T02 ledgers. The inspected 2025 period is
retrospective, not untouched OOS. CLI verifies D06; real strategy reruns are T06.
Run from repo root: python scripts/lubpaa4_per_trade_analysis.py
"""
import os
import sys
import numpy as np
import pandas as pd

from pathlib import Path
if __name__ == '__main__' and __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.paths import PATHS,require_file,resolve_path
from src.simulation.trading_engine import get_ml_predictions_for_symbol,ECXTradingSimulator
from src.models.prediction_availability import PredictionUnavailable
from src.simulation.execution import run_ml_execution,completed_round_trips,MIN_HOLD_BARS,ML_THRESHOLD
from src.config import INITIAL_CAPITAL,TRANSACTION_FEE_PCT as FEE_RATE,DEFAULT_START_DATE



def run_per_trade_analysis(df, symbol, start_date=DEFAULT_START_DATE, *, inference_service=None,model_id=None):
    """T03 exact-instrument synthetic validation; real strategy reports remain T06."""
    from src.simulation.backtest_data import require_source,BacktestDataError
    from src.simulation.trading_engine import backtest_strategies
    try:
        source=require_source(df);key=source.resolve(symbol)
    except BacktestDataError as exc:raise PredictionUnavailable(exc.code,str(exc)) from exc
    if inference_service is None:
        from src.models.prediction_availability import NO_MODEL_REASON
        raise PredictionUnavailable('no_compatible_model',NO_MODEL_REASON)
    result=backtest_strategies(source,instrument_id=key,start_date=start_date,
        inference_service=inference_service,model_id=model_id,execute=True,sizing_epsilon=0.)
    if result['ml_status']['status']!='available':
        raise PredictionUnavailable(result['ml_status']['code'],result['ml_status']['reason'])
    return completed_round_trips(result['accounts']['ml'].trade_history,key,start_date=start_date)



def print_summary(symbol: str, label: str, tp: list):
    from src.simulation.performance import round_trip_statistics
    summary=round_trip_statistics(tp)
    print(f"\n=== {symbol} - {label} (completed round trips: {summary['completed_round_trips']}) ===")
    print(f"  Completed-trip gross P&L (pre-fee): {summary['gross_pnl']:,.2f} ETB")
    print(f"  Fees on completed trips only: {summary['completed_trip_fees']:,.2f} ETB")
    print(f"  Completed-trip net P&L: {summary['net_pnl']:,.2f} ETB")
    rate='Unavailable (no completed round trips)' if summary['win_rate'] is None else f"{summary['win_rate']*100:.2f}%"
    print(f"  Completed-trip win rate (all trips, including break-even): {rate}")
    print(f"  Profitable / losing / break-even: {summary['profitable']} / {summary['losing']} / {summary['break_even']}")
    print("  Sale-event statistics and account-wide fees are separate; no significance is inferred.")


def main(input_path=None,output_path=None,**kwargs):
    from src.simulation.backtest_data import BacktestSource
    source=BacktestSource.from_d06(PATHS.approved_dataset if input_path is None else input_path)
    print(source.instruments().to_string(index=False))
    raise PredictionUnavailable('real_strategy_runs_deferred',
        'D06 preparation verified. Select an exact instrument using src.simulation.backtest_data; real ECX strategy experiments/exports remain T06.')



if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    try:
        main(args.input,args.output)
    except PredictionUnavailable as exc:
        raise SystemExit(exc.reason) from None
