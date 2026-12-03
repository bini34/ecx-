"""D05 supervised labels for D04 candidates; never infer a next business day.

The target is the immediate next dated observation of the same instrument,
including an unpriced observation. Dates are observation dates, NOT verified
publication/receipt timestamps. No training split or artifact migration here.
"""
# Direct CLI startup only; normal imports never mutate sys.path.
if __name__ == '__main__' and __package__ in (None, ''):
    import sys
    from pathlib import Path as _BootstrapPath
    sys.path.insert(0,str(_BootstrapPath(__file__).resolve().parents[1]))

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering import REQUIRED_FEATURES

CATEGORICAL_INPUTS = ('processing_type', 'origin', 'grade', 'warehouse')
MODEL_INPUT_COLUMNS = tuple(REQUIRED_FEATURES) + CATEGORICAL_INPUTS
TARGET_COLUMNS = (
    'feature_observation_date', 'target_observation_date',
    'target_observation_id', 'target_instrument_id',
    'target_price_t_plus_1', 'target_horizon_calendar_days',
    'target_price_change', 'target_price_ratio', 'target_return_pct',
    'target_direction_t_plus_1', 'target_price_available', 'target_available',
    'target_availability_status', 'target_exclusion_reason',
    'feature_target_eligible',
)


def select_model_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Explicit candidate input allowlist; no labels, IDs or future metadata.

    This does not fit encoders, fill values, select eligible rows or change the
    legacy trainer. Existing models are incompatible with this candidate schema.
    """
    return df.loc[:, list(MODEL_INPUT_COLUMNS)].copy()


def build_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Retain every D04 row and flag unavailable next-price/movement labels.

    Complete movement labels require BOTH current and immediate next price.
    Next price alone remains auditable when only the current price is unknown.
    Final rows have no target date, identity, horizon, price or direction.
    """
    required = {'trade_date', 'instrument_id', 'observation_id', 'symbol',
                'warehouse', 'production_year', 'closing_price_birr',
                'feature_eligible'}
    missing = required - set(df)
    if missing:
        raise ValueError(f'Missing D04 candidate columns: {sorted(missing)}')
    if set(TARGET_COLUMNS) & set(df) or any(c.startswith('target_') for c in df):
        raise ValueError('Input must be a feature-only candidate')
    if df.empty:
        raise ValueError('At least one observation required')
    d = df.copy(deep=True)
    d['trade_date'] = pd.to_datetime(d.trade_date, errors='raise')
    if (d.trade_date.isna().any() or d.trade_date.dt.tz is not None
            or not d.trade_date.eq(d.trade_date.dt.normalize()).all()):
        raise ValueError('Date-only observations required')
    identity = ['instrument_id', 'observation_id', 'symbol', 'warehouse', 'production_year']
    if d[identity].isna().any().any() or any(
            d[c].astype(str).str.strip().eq('').any() for c in identity):
        raise ValueError('Missing identity')
    if not (np.isfinite(d.production_year) & d.production_year.mod(1).eq(0)).all():
        raise ValueError('Invalid production year')
    expected = [json.dumps([r.symbol, r.warehouse, int(r.production_year)],
                          ensure_ascii=False, separators=(',', ':')) for r in d.itertuples()]
    if d.instrument_id.tolist() != expected:
        raise ValueError('Inconsistent instrument identity')
    if d.observation_id.duplicated().any() or d.duplicated(['instrument_id', 'trade_date']).any():
        raise ValueError('Duplicate observation identity')
    price = d.closing_price_birr
    if (price.notna() & (~np.isfinite(price) | price.le(0))).any():
        raise ValueError('Price must be positive finite or missing')
    if not pd.api.types.is_bool_dtype(d.feature_eligible) or d.feature_eligible.isna().any():
        raise ValueError('feature_eligible must contain non-null booleans')
    d = d.sort_values(['trade_date', 'instrument_id']).reset_index(drop=True)
    g = d.groupby('instrument_id', sort=False)
    d['feature_observation_date'] = d.trade_date
    d['target_observation_date'] = g.trade_date.shift(-1)
    d['target_observation_id'] = g.observation_id.shift(-1)
    d['target_instrument_id'] = g.instrument_id.shift(-1)
    d['target_price_t_plus_1'] = g.closing_price_birr.shift(-1)
    d['target_horizon_calendar_days'] = (
        d.target_observation_date - d.trade_date).dt.days.astype('Int64')
    paired = d.target_observation_date.notna()
    next_missing = paired & d.target_price_t_plus_1.isna()
    current_missing = d.closing_price_birr.isna()
    d['target_price_available'] = paired & ~next_missing
    d['target_available'] = d.target_price_available & ~current_missing
    valid = d.target_available
    d['target_price_change'] = (d.target_price_t_plus_1 - d.closing_price_birr).where(valid)
    d['target_price_ratio'] = (d.target_price_t_plus_1 / d.closing_price_birr).where(valid)
    d['target_return_pct'] = (100 * d.target_price_change / d.closing_price_birr).where(valid)
    d['target_direction_t_plus_1'] = np.sign(d.target_price_change)
    d['target_availability_status'] = np.select(
        [~paired, next_missing & current_missing, next_missing, current_missing],
        ['no_next_observation', 'missing_both_prices', 'missing_next_price', 'missing_current_price'],
        default='available')
    d['target_exclusion_reason'] = d.target_availability_status.where(~valid, '')
    d['feature_target_eligible'] = d.feature_eligible & valid
    return d


def boundary_crossings(df: pd.DataFrame, cutoff='2025-01-01') -> pd.Series:
    """Audit potential date-boundary overlap, including unpriced pairs.

    No rows are removed and no train/test partition is constructed (M01).
    Receipt timing is unknown; target date is only a dated lower bound.
    """
    origin = pd.Timestamp(cutoff)
    if origin.tz is not None or origin != origin.normalize():
        raise ValueError('Cutoff must be a timezone-naive date')
    return (pd.to_datetime(df.feature_observation_date).lt(origin)
            & pd.to_datetime(df.target_observation_date).ge(origin))


def main():
    from src.paths import PATHS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=PATHS.validation/'D04/features.csv')
    parser.add_argument('--output', type=Path, default=PATHS.validation/'D05/generated/targets.csv')
    args = parser.parse_args()
    if args.output.exists() or args.input.resolve() == args.output.resolve():
        parser.error('Refusing to overwrite an existing output or input')
    d = pd.read_csv(args.input, dtype={'grade': str}, low_memory=False)
    result = build_targets(d)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, mode='x')
    print(f'Wrote {len(result)} candidate observations; {int(result.feature_target_eligible.sum())} jointly eligible')


if __name__ == '__main__':
    main()
