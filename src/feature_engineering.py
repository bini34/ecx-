"""D04 causal feature-only preparation for approved D03 daily cohorts.

No targets, price imputation, model training or live output replacement.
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

PRICE_LAGS = (1, 2, 3, 5, 10, 20)
PRICE_WINDOWS = (7, 14, 30)
MIN_HISTORY = 30
CUTOFF = 'after_close_all_records_received'
INSTRUMENT_FEATURES = (
    ['days_since_last_trade'] + [f'price_lag_{n}' for n in PRICE_LAGS]
    + [f'price_rolling_{stat}_{n}' for n in PRICE_WINDOWS
       for stat in ('mean', 'std', 'min', 'max')]
    + ['return_1d', 'return_5d', 'momentum_10d', 'rsi_14',
       'vol_lag_1', 'vol_rolling_mean_7', 'vol_ratio_7d'])
MARKET_FEATURES = [
    'market_vwap', 'market_total_vol', 'market_active_symbols',
    'market_active_instruments', 'market_priced_volume_ton',
    'market_unknown_price_volume_ton', 'market_price_volume_coverage',
    'market_vwap_ma7', 'market_vwap_ma30', 'market_momentum_7d']
CURRENT_FEATURES = ['closing_price_birr', 'price_birr_per_kg', 'volume_ton',
                    'production_year', 'year', 'month', 'day', 'day_of_week',
                    'quarter', 'is_harvest_season', 'is_byproduct']
REQUIRED_FEATURES = CURRENT_FEATURES + INSTRUMENT_FEATURES + MARKET_FEATURES


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Full-window simple RSI; no warm-up fill. Call with prices.shift(1).

    A fully observed flat window is 50, gains-only 100, losses-only 0.
    """
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).rolling(period, min_periods=period).mean()
    total = gain + loss
    return (100 * gain / total).mask(total.eq(0) & total.notna(), 50.0)


def create_market_index(df: pd.DataFrame) -> pd.DataFrame:
    """After-close known-price composite, NOT official/executable VWAP.

    Unknown-price cohort volume is excluded from the VWAP denominator only;
    total and unknown volume/coverage are explicit. Market rolling windows
    include today and require full 7/30 observed market dates.
    """
    d = df.copy()
    d['trade_date'] = pd.to_datetime(d['trade_date'])
    priced = d.closing_price_birr.notna()
    d['_priced_volume'] = d.volume_ton.where(priced, 0.0)
    d['_unknown_volume'] = d.volume_ton.where(~priced, 0.0)
    d['_weighted_price'] = (d.closing_price_birr * d.volume_ton).where(priced, 0.0)
    market = d.groupby('trade_date', sort=True).agg(
        market_total_vol=('volume_ton', 'sum'),
        market_active_symbols=('symbol', 'nunique'),
        market_active_instruments=('instrument_id', 'nunique'),
        market_priced_volume_ton=('_priced_volume', 'sum'),
        market_unknown_price_volume_ton=('_unknown_volume', 'sum'),
        _weighted_price=('_weighted_price', 'sum')).reset_index()
    denominator = market.market_priced_volume_ton.where(market.market_priced_volume_ton.gt(0))
    market['market_vwap'] = market.pop('_weighted_price') / denominator
    market['market_price_volume_coverage'] = market.market_priced_volume_ton / market.market_total_vol
    for window in (7, 30):
        market[f'market_vwap_ma{window}'] = market.market_vwap.rolling(
            window, min_periods=window).mean()
    market['market_momentum_7d'] = market.market_vwap / market.market_vwap_ma7 - 1
    return market


def _validate_input(df):
    required = set(CURRENT_FEATURES + ['trade_date', 'symbol', 'warehouse',
                                      'instrument_id', 'observation_id'])
    missing = required - set(df)
    if missing:
        raise ValueError(f'D03 candidate columns required: {sorted(missing)}')
    if any(c.startswith('target_') for c in df):
        raise ValueError('D04 accepts feature-only D03 observations; targets belong to D05')
    collisions = set(INSTRUMENT_FEATURES + MARKET_FEATURES + ['feature_eligible']) & set(df)
    if collisions:
        raise ValueError(f'Already-engineered columns: {sorted(collisions)}')
    d = df.copy(deep=True)
    d['trade_date'] = pd.to_datetime(d.trade_date, errors='raise')
    if (d.trade_date.isna().any() or d.trade_date.dt.tz is not None
            or not d.trade_date.eq(d.trade_date.dt.normalize()).all()):
        raise ValueError('D03 date-only observations required; no fabricated timestamps')
    identity = ['symbol', 'warehouse', 'production_year', 'instrument_id', 'observation_id']
    if d[identity].isna().any().any() or any(
            d[c].astype(str).str.strip().eq('').any() for c in identity):
        raise ValueError('Missing instrument identity')
    if d.duplicated(['instrument_id', 'trade_date']).any() or d.observation_id.duplicated().any():
        raise ValueError('Duplicate D03 observation identity')
    if not np.isfinite(d.production_year).all() or not d.production_year.mod(1).eq(0).all():
        raise ValueError('Invalid production-year identity')
    expected = [json.dumps([r.symbol, r.warehouse, int(r.production_year)],
                          ensure_ascii=False, separators=(',', ':')) for r in d.itertuples()]
    if d.instrument_id.tolist() != expected:
        raise ValueError('instrument_id disagrees with symbol/warehouse/production-year')
    if not (np.isfinite(d.volume_ton) & d.volume_ton.gt(0)).all():
        raise ValueError('Positive finite D03 volume required')
    price = d.closing_price_birr
    if (price.notna() & (~np.isfinite(price) | price.le(0))).any():
        raise ValueError('Prices must be positive finite or explicitly missing')
    if 'price_complete' in d and not d.price_complete.eq(price.notna()).all():
        raise ValueError('price_complete contradicts nullable D03 close')
    return d.sort_values(['trade_date', 'instrument_id']).reset_index(drop=True)


def engineer_features(df: pd.DataFrame, *, prediction_cutoff=CUTOFF) -> pd.DataFrame:
    """Feature-only candidate; retain all rows with missingness/eligibility audit.

    Instrument windows exclude today; no fill. Eligibility needs 30 prior
    observations, no missing prices in those 30 or today, full market windows,
    and every required input finite. Partial market coverage is exposed/allowed.
    Source release times are an assumption, not verified receipt timestamps.
    """
    if prediction_cutoff != CUTOFF:
        raise ValueError(f'Only {CUTOFF} is supported; pre-close market use forbidden')
    d = _validate_input(df)
    if d.empty:
        raise ValueError('At least one D03 observation is required')
    market = create_market_index(d)
    groups = []
    for _, group in d.groupby('instrument_id', sort=True):
        g = group.sort_values('trade_date').copy()
        past = g.closing_price_birr.shift(1)
        g['history_observations'] = np.arange(len(g))
        g['history_known_price_observations'] = g.closing_price_birr.notna().shift(
            1, fill_value=False).cumsum().astype(int)
        g['missing_price_in_prior_30'] = g.closing_price_birr.isna().shift(
            1, fill_value=False).rolling(30, min_periods=1).sum().astype(int)
        g['current_price_missing'] = g.closing_price_birr.isna()
        g['days_since_last_trade'] = g.trade_date.diff().dt.days
        for lag in PRICE_LAGS:
            g[f'price_lag_{lag}'] = g.closing_price_birr.shift(lag)
        for window in PRICE_WINDOWS:
            roll = past.rolling(window, min_periods=window)
            for stat in ('mean', 'std', 'min', 'max'):
                g[f'price_rolling_{stat}_{window}'] = getattr(roll, stat)()
        g['return_1d'] = past.pct_change(1, fill_method=None)
        g['return_5d'] = past.pct_change(5, fill_method=None)
        # Named legacy formula: t-1 versus t-10 (nine row intervals).
        g['momentum_10d'] = past / g.price_lag_10 - 1
        g['rsi_14'] = compute_rsi(past)
        g['vol_lag_1'] = g.volume_ton.shift(1)
        g['vol_rolling_mean_7'] = g.volume_ton.shift(1).rolling(7, min_periods=7).mean()
        g['vol_ratio_7d'] = g.vol_lag_1 / g.vol_rolling_mean_7
        groups.append(g)
    featured = pd.concat(groups, ignore_index=True).merge(
        market, on='trade_date', how='left', validate='many_to_one')
    featured = featured.sort_values(['trade_date', 'instrument_id']).reset_index(drop=True)
    for column in REQUIRED_FEATURES:
        featured[f'missing__{column}'] = featured[column].isna()
    available = np.isfinite(featured[REQUIRED_FEATURES].to_numpy(dtype=float)).all(axis=1)
    reasons = []
    for row, finite in zip(featured.itertuples(), available):
        reason = []
        if row.history_observations < MIN_HISTORY:
            reason.append('insufficient_history_30')
        if row.current_price_missing:
            reason.append('missing_current_price')
        if row.missing_price_in_prior_30:
            reason.append('missing_price_in_prior_30')
        if pd.isna(row.market_vwap_ma30):
            reason.append('insufficient_or_missing_market_history_30')
        if not finite:
            reason.append('unavailable_required_feature')
        reasons.append(';'.join(reason))
    featured['exclusion_reasons'] = reasons
    featured['feature_eligible'] = featured.exclusion_reasons.eq('')
    featured['prediction_cutoff'] = prediction_cutoff
    return featured


if __name__ == '__main__':
    from src.paths import PATHS
    parser = argparse.ArgumentParser(description='D04 feature-only candidate; no live promotion')
    parser.add_argument('--input', default=PATHS.validation/'D03/candidate.csv')
    parser.add_argument('--output', default=PATHS.validation/'D04/generated/features.csv')
    args = parser.parse_args()
    output = Path(args.output)
    if output.resolve() == Path(args.input).resolve():
        raise ValueError('Cannot overwrite input')
    if output.exists():
        raise FileExistsError('Use a fresh candidate output; overwrites are refused')
    result = engineer_features(pd.read_csv(args.input))
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, mode='x')
    print(f'{len(result)} rows, {int(result.feature_eligible.sum())} eligible; no targets or live replacement')
