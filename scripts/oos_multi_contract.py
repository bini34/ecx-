"""
Historical multi-contract report helpers; T03 CLI verifies D06 preparation only.

The historical report used the same retrospective window and rules as the engine
(start_date 2025-01-01, 1,000,000 ETB, 0.2% fee, next-bar execution, all-in/all-out,
ML predicted-return threshold 1%, ML_MIN_HOLD = 5) for a fixed contract list.

scripts/oos_backtest_check.py is not in this repository; this script is the
multi-contract extension of that check. Real strategy reruns remain T06; the
corrected engine requires explicit instrument identity and frozen decision orders.

Run from the repository root:
    python scripts/oos_multi_contract.py
"""
import os
import sys

import pandas as pd
from scipy.stats import binomtest

from pathlib import Path
if __name__ == '__main__' and __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.paths import PATHS,require_file,resolve_path
from src.simulation.trading_engine import backtest_strategies
from src.models.prediction_availability import PredictionUnavailable
from src.config import DEFAULT_START_DATE as START_DATE
from scripts.lubpaa4_per_trade_analysis import run_per_trade_analysis

CONTRACTS = ['LWSD2', 'LUBPAA4', 'LUBPAA5', 'LUBPAA3', 'LUBPAA2', 'LWBP2', 'LWBP3']

# Reasons are selection facts, not performance claims.
SELECTION_REASON = {
    'LUBPAA4': 'Most-traded contract in the dataset (rank 1 by transaction count).',
    'LWSD2': 'Early representative washed Sidama contract (rank 8 by transaction count).',
    'LUBPAA5': 'Next liquid unwashed Addis by-product grade, included so the OOS check is not limited to LUBPAA4.',
    'LUBPAA3': 'Liquid unwashed Addis by-product grade, included so the OOS check is not limited to LUBPAA4.',
    'LUBPAA2': 'Liquid unwashed Addis by-product grade, included so the OOS check is not limited to LUBPAA4.',
    'LWBP2': 'Liquid washed by-product contract, included as a second processing family beside washed Sidama.',
    'LWBP3': 'Liquid washed by-product contract, included as a second processing family beside washed Sidama.',
}


def win_rate_pvalue(wins: int, n: int) -> float:
    """Two-sided binomial test of round-trip wins against a 50% coin-flip."""
    if n <= 0:
        return float('nan')
    return float(binomtest(wins, n, 0.5, alternative='two-sided').pvalue)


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
