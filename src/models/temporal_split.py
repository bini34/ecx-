"""M01 observation-date split under D04's after-close receipt assumption.

Actual ECX publication timestamps are unknown. This verifies date boundaries,
not real-time receipt. No fitting, imputation or maximum-horizon policy.
"""
from dataclasses import dataclass
import json
from pathlib import Path
from src.paths import PATHS

import numpy as np
import pandas as pd

from src.target_preparation import MODEL_INPUT_COLUMNS, select_model_inputs

DEFAULT_CUTOFF = '2025-01-01'
DEFAULT_DATA_PATH = PATHS.validation/'D05/targets.csv'


@dataclass
class TemporalSplit:
    audit: pd.DataFrame

    @property
    def train(self):
        return self.audit.loc[self.audit.split_partition.eq('train')].copy()

    @property
    def test(self):
        return self.audit.loc[self.audit.split_partition.eq('test')].copy()


def _date(value):
    result = pd.Timestamp(value)
    if pd.isna(result) or result.tz is not None or result != result.normalize():
        raise ValueError('Boundaries must be timezone-naive calendar dates')
    return result


def temporal_split(df, *, cutoff=DEFAULT_CUTOFF, evaluation_end=None):
    """Keep all rows; exclude cross-boundary train labels rather than reassign.

    Test features AND target dates must be <= the optional inclusive endpoint.
    Without an endpoint, all archived post-cutoff labels may be evaluated.
    Bad per-row metadata is excluded with reasons; incompatible schemas and
    duplicate observation IDs fail clearly. Inputs are never mutated.
    """
    required = set(MODEL_INPUT_COLUMNS) | {
        'trade_date', 'feature_observation_date', 'target_observation_date',
        'instrument_id', 'observation_id', 'symbol', 'target_instrument_id',
        'target_observation_id', 'target_price_t_plus_1', 'target_available',
        'feature_eligible', 'feature_target_eligible', 'target_price_ratio'}
    missing = required - set(df)
    if missing:
        raise ValueError(f'D05 candidate required; incompatible legacy dataset. Missing: {sorted(missing)}')
    start = _date(cutoff)
    end = None if evaluation_end is None else _date(evaluation_end)
    if end is not None and end < start:
        raise ValueError('Evaluation endpoint must be on/after cutoff')
    if df.observation_id.duplicated().any():
        raise ValueError('Duplicate observation IDs; use the full D05 candidate')
    for c in ('feature_eligible', 'target_available', 'feature_target_eligible'):
        if not pd.api.types.is_bool_dtype(df[c]) or df[c].isna().any():
            raise ValueError(f'{c} must be non-null boolean')
    d = df.copy(deep=True).reset_index(drop=True)
    reasons = pd.Series('', index=d.index, dtype=object)

    def exclude(mask, reason):
        nonlocal reasons
        reasons = reasons + np.where(mask, reason + ';', '')

    dates = {}
    for c in ('trade_date', 'feature_observation_date', 'target_observation_date'):
        dates[c] = pd.to_datetime(d[c], errors='coerce', format='mixed')
        if not pd.api.types.is_datetime64_ns_dtype(dates[c]):
            raise ValueError('Timezone-naive date-only metadata required')
        exclude(dates[c].isna() | dates[c].ne(dates[c].dt.normalize()), 'invalid_' + c)
        d[c] = dates[c]
    f, t = dates['feature_observation_date'], dates['target_observation_date']
    exclude(f.ne(dates['trade_date']), 'feature_date_mismatch')
    exclude(t.le(f), 'nonforward_target_date')
    identities = []
    for r in d.itertuples():
        try:
            valid = (pd.notna(r.production_year) and np.isfinite(float(r.production_year))
                     and float(r.production_year).is_integer()
                     and all(pd.notna(v) and str(v).strip() for v in
                             (r.symbol, r.warehouse, r.instrument_id, r.observation_id)))
            expected = json.dumps([r.symbol, r.warehouse, int(r.production_year)],
                                  ensure_ascii=False, separators=(',', ':')) if valid else None
            identities.append(bool(valid and expected == r.instrument_id))
        except (ValueError, TypeError, OverflowError):
            identities.append(False)
    exclude(~pd.Series(identities, index=d.index), 'invalid_instrument_identity')
    exclude(d.duplicated(['instrument_id', 'feature_observation_date'], keep=False), 'duplicate_instrument_date')
    lookup = d.set_index('observation_id')
    successor_instrument = d.target_observation_id.map(lookup.instrument_id)
    successor_identity_valid = d.target_observation_id.map(
        pd.Series(identities, index=d.observation_id))
    successor_date = pd.to_datetime(d.target_observation_id.map(lookup.feature_observation_date),
                                   errors='coerce', format='mixed')
    exclude(successor_identity_valid.ne(True) | d.target_instrument_id.ne(d.instrument_id) | successor_instrument.ne(d.instrument_id)
            | successor_date.ne(t), 'invalid_target_identity')
    successor_price = d.target_observation_id.map(lookup.closing_price_birr)
    exclude(~(d.target_price_t_plus_1.eq(successor_price)
              | (d.target_price_t_plus_1.isna() & successor_price.isna())), 'target_price_mismatch')
    exclude(~np.isclose(d.target_price_ratio, d.target_price_t_plus_1 / d.closing_price_birr,
                        equal_nan=True), 'target_ratio_mismatch')
    for c in ('closing_price_birr', 'target_price_t_plus_1', 'target_price_ratio'):
        numeric = pd.to_numeric(d[c], errors='coerce')
        exclude(numeric.isna() | ~np.isfinite(numeric) | numeric.le(0), 'invalid_' + c)
    exclude(~d.feature_eligible, 'feature_ineligible')
    exclude(~d.target_available, 'target_ineligible')
    exclude(~d.feature_target_eligible, 'joint_ineligible')
    numeric_inputs = select_model_inputs(d).drop(columns=['processing_type', 'origin', 'grade', 'warehouse'])
    numeric_inputs = numeric_inputs.apply(pd.to_numeric, errors='coerce')
    exclude(~np.isfinite(numeric_inputs).all(axis=1), 'unavailable_model_input')
    exclude(f.lt(start) & t.ge(start), 'training_target_at_or_after_cutoff')
    if end is not None:
        exclude(f.ge(start) & (f.gt(end) | t.gt(end)), 'after_evaluation_endpoint')
    d['split_exclusion_reasons'] = reasons.str.rstrip(';')
    eligible = reasons.eq('')
    d['split_partition'] = np.select([eligible & f.lt(start), eligible & f.ge(start)],
                                      ['train', 'test'], default='excluded')
    d = d.sort_values(['feature_observation_date', 'instrument_id', 'observation_id']).reset_index(drop=True)
    train = d.split_partition.eq('train')
    test = d.split_partition.eq('test')
    assert not set(d.loc[train, 'observation_id']) & set(d.loc[test, 'observation_id'])
    assert pd.to_datetime(d.loc[train, 'target_observation_date']).lt(start).all()
    return TemporalSplit(d)


def load_temporal_split(path=DEFAULT_DATA_PATH, **kwargs):
    return temporal_split(pd.read_csv(path, dtype={'grade': str}, low_memory=False), **kwargs)
