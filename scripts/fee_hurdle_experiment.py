"""
Historical fee-hurdle report helpers. Corrected execution accepts explicit
synthetic-validation sources and trusted services only; the CLI verifies D06
preparation without executing real strategies. T06 owns empirical reruns.
Run from repo root: python scripts/fee_hurdle_experiment.py
"""
import sys
import pandas as pd

from pathlib import Path
if __name__ == '__main__' and __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.paths import PATHS,require_file,resolve_path
from src.simulation.trading_engine import ECXTradingSimulator, get_ml_predictions_for_symbol
from src.models.prediction_availability import PredictionUnavailable
from src.simulation.execution import run_ml_execution,MIN_HOLD_BARS
from src.config import INITIAL_CAPITAL,DEFAULT_START_DATE

THRESHOLDS = [0.004, 0.006, 0.008, 0.010, 0.015, 0.020, 0.030, 0.040, 0.050]


def run_hurdle_sweep(df,symbol,start_date=DEFAULT_START_DATE,*,inference_service=None,model_id=None):
    """Existing fixed thresholds on explicit synthetic causal sources only."""
    from src.simulation.backtest_data import require_source,BacktestDataError
    from src.simulation.trading_engine import backtest_strategies
    try:
        source=require_source(df);key=source.resolve(symbol)
    except BacktestDataError as exc:raise PredictionUnavailable(exc.code,str(exc)) from exc
    if inference_service is None:
        from src.models.prediction_availability import NO_MODEL_REASON
        raise PredictionUnavailable('no_compatible_model',NO_MODEL_REASON)
    results=[]
    for threshold in THRESHOLDS:
        result=backtest_strategies(source,instrument_id=key,start_date=start_date,ml_threshold=threshold,
            inference_service=inference_service,model_id=model_id,execute=True,sizing_epsilon=0.)
        if result['ml_status']['status']!='available':
            raise PredictionUnavailable(result['ml_status']['code'],result['ml_status']['reason'])
        sim=result['accounts']['ml']
        from src.simulation.performance import display_metrics
        report=next(v for label,v in result['performance_reports'].items() if label.startswith('ML Signal Strategy'))
        metrics=display_metrics(report)
        final=metrics['Final Value (ETB)']
        if final is None:
            raise PredictionUnavailable('missing_mark','Final portfolio equity is unknown; no invented profitability report.')
        results.append(dict(symbol=key,instrument_id=key,window=start_date or 'full_retrospective',
            threshold_pct=threshold*100,return_pct=None if metrics['Total Return (%)'] is None else round(metrics['Total Return (%)'],2),
            trades=len(sim.trade_history),fees_etb=round(sim.total_fees_paid,2),final_etb=round(final,2),
            benchmark_status=result['benchmark_status'],performance_report=report))
    return results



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
