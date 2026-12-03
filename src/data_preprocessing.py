"""
ECX Coffee Price Prediction & Trading Platform
Data Preprocessing Pipeline
"""

# Direct CLI startup only; normal imports never mutate sys.path.
if __name__ == '__main__' and __package__ in (None, ''):
    import sys
    from pathlib import Path as _BootstrapPath
    sys.path.insert(0,str(_BootstrapPath(__file__).resolve().parents[1]))

import hashlib
import json
import math
from decimal import Decimal, localcontext
from numbers import Integral
from pathlib import Path
import re
import pandas as pd
import numpy as np


def clean_origin_name(origin_raw: str, is_bp: bool, warehouse: str) -> str:
    """Normalize origin string based on ECX regions."""
    origin = origin_raw.strip()
    origin_lower = origin.lower()

    if 'addis' in origin_lower:
        return 'Addis Ababa'
    elif 'dire dawa' in origin_lower or 'diredawa' in origin_lower:
        return 'Dire Dawa'
    elif 'sidama' in origin_lower:
        return 'Sidama'
    elif 'yirgachefe' in origin_lower or 'yirgacheffe' in origin_lower:
        return 'Yirgachefe'
    elif 'jimma' in origin_lower:
        return 'Jimma'
    elif 'guji' in origin_lower:
        return 'Guji'
    elif 'wellega' in origin_lower or 'wollege' in origin_lower:
        return 'Wellega'
    elif 'kefa' in origin_lower or 'kaffa' in origin_lower:
        return 'Kefa'
    elif 'bench maji' in origin_lower or 'benchmaji' in origin_lower:
        return 'Bench Maji'
    elif 'godere' in origin_lower:
        return 'Godere'
    elif 'shaka' in origin_lower:
        return 'Shaka'
    elif 'amaro' in origin_lower:
        return 'Amaro'
    elif 'west arsi' in origin_lower:
        return 'West Arsi'
    elif 'ilubabour' in origin_lower or 'illubabor' in origin_lower:
        return 'Ilubabour'
    elif 'wolaita' in origin_lower or 'wolayita' in origin_lower:
        return 'Wolaita'
    elif 'kembata' in origin_lower:
        return 'Kembata'
    elif 'bale' in origin_lower:
        return 'Bale'
    elif 'harar' in origin_lower or 'harrar' in origin_lower:
        return 'Harar'
    elif is_bp:
        # Infer region from warehouse if by-product origin isn't explicit
        wh = warehouse.strip().lower()
        if 'saris' in wh:
            return 'Addis Ababa'
        elif 'diredawa' in wh:
            return 'Dire Dawa'
        return 'General By-Product'
    
    return origin.title() if origin else 'Other'


def parse_coffee_description(desc: str, warehouse: str):
    """
    Decomposes ECX coffee contract description into domain features:
    - Processing: Washed / Unwashed
    - Origin: Region of origin
    - Grade: 1, 2, 3, 4, 5, BA, BB
    - Is_ByProduct: True / False
    """
    clean_desc = ' '.join(str(desc).strip().split())

    # Processing type
    if re.search(r'\bunwashed\b', clean_desc, re.IGNORECASE):
        processing = 'Unwashed'
    elif re.search(r'\bwashed\b', clean_desc, re.IGNORECASE):
        processing = 'Washed'
    else:
        processing = 'Unknown'

    # By-Product flag
    is_byproduct = bool(re.search(r'\bby[\s-]?product\b', clean_desc, re.IGNORECASE))

    # Grade extraction (digits or BA/BB at the tail)
    grade_match = re.search(r'(\d+|BA|BB)$', clean_desc)
    grade = grade_match.group(1) if grade_match else 'Other'

    # Origin extraction
    temp_text = clean_desc
    tokens_to_remove = ['Local', 'Unwashed', 'Washed', 'washed', 'By Product', 'by product', 'ByProduct', grade]
    for token in tokens_to_remove:
        temp_text = re.sub(r'\b' + re.escape(token) + r'\b', '', temp_text, flags=re.IGNORECASE)
    
    raw_origin = temp_text.strip()
    origin = clean_origin_name(raw_origin, is_byproduct, warehouse)

    return processing, origin, grade, is_byproduct


COLUMN_MAPPING = {
    'Trade Date': 'trade_date', 'Commodity Name': 'commodity_name',
    'Description': 'description', 'Symbol': 'symbol',
    'Closing Price Birr per feresula': 'closing_price_birr',
    'Trade Volume in Ton': 'volume_ton', 'Warehouse': 'warehouse',
    'Production Year': 'production_year',
}
IDENTITY_COLUMNS = ['trade_date', 'symbol', 'warehouse', 'production_year']
DOMAIN_COLUMNS = ['processing_type', 'origin', 'grade', 'is_byproduct']
CORE_COLUMNS = list(COLUMN_MAPPING.values()) + DOMAIN_COLUMNS + [
    'price_birr_per_kg', 'volume_feresula', 'trade_value_birr',
    'year', 'month', 'day', 'day_of_week', 'quarter', 'is_month_start',
    'is_month_end', 'is_harvest_season',
]
CANDIDATE_COLUMNS = CORE_COLUMNS + [
    'instrument_id', 'observation_id', 'source_file_sha256', 'source_sheet',
    'source_count', 'source_record_ids', 'price_complete', 'price_basis',
    'known_trade_value_birr', 'unknown_price_volume_ton',
]
FERESULAS_PER_TON = 1000.0 / 17.0


def reconcile_known_value_groups(source_groups, reported_values):
    """Require independently correct rounding for every nonnegative partition.

    Decimal.from_float preserves the existing binary computations exactly; no
    source/unit semantics change. Precision spans all input exponents plus the
    carry digits needed for addition. A tiny omitted partition cannot disappear
    inside a large global relative tolerance. Nonfinite inputs/totals fail.
    """
    groups = [[float(v) for v in group] for group in source_groups]
    reported = [float(v) for v in reported_values]
    if len(groups) != len(reported):
        raise ValueError('Known-value partition count mismatch')
    values = [v for group in groups for v in group] + reported
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError('Known-value reconciliation requires finite nonnegative values')
    decimals = [Decimal.from_float(v) for v in values]
    precision = max(28, max((v.adjusted() for v in decimals), default=0)
                    - min((v.as_tuple().exponent for v in decimals), default=0)
                    + 1 + len(str(max(1, len(values)))))
    with localcontext() as context:
        context.prec = precision
        source_total = Decimal(0)
        represented_total = Decimal(0)
        bound = Decimal(0)
        for i, (group, actual) in enumerate(zip(groups, reported)):
            exact = sum((Decimal.from_float(v) for v in group), Decimal(0))
            expected = float(exact)
            if not math.isfinite(expected):
                raise ValueError(f'Nonfinite known-value total in partition {i}')
            if actual != expected:
                raise ValueError(f'Known-value reconciliation failed in partition {i}: '
                                 f'reported {actual!r}, correctly rounded reference {expected!r}')
            source_total += exact
            represented_total += Decimal.from_float(actual)
            bound += Decimal.from_float(math.ulp(expected)) / 2
        if not math.isfinite(float(source_total)) or not math.isfinite(float(represented_total)):
            raise ValueError('Nonfinite global known-value total')
        residual = represented_total - source_total
        if abs(residual) > bound:
            raise ValueError('Known-value residual exceeds the proven rounding bound')
        return {'method': 'exact_binary_decimal_per_partition_correct_rounding',
                'exact_source_etb': str(source_total),
                'exact_represented_etb': str(represented_total),
                'exact_residual_etb': str(residual),
                'rounding_bound_etb': str(bound),
                'partition_count': len(groups), 'decimal_precision': precision}


def _finite_known_sum(values):
    try:
        total = math.fsum(values)
    except OverflowError as exc:
        raise ValueError('Nonfinite aggregated known trade value') from exc
    if not math.isfinite(total):
        raise ValueError('Nonfinite aggregated known trade value')
    return total


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _source_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value.isoformat() if hasattr(value, 'isoformat') else value


def _date_only(value):
    try:
        if pd.isna(value):
            return pd.NaT
        date = pd.Timestamp(value)
        # No truncation of a timestamp into an invented date-level sequence.
        return date if date.tzinfo is None and date == date.normalize() else pd.NaT
    except (ValueError, TypeError, OverflowError):
        return pd.NaT


def build_daily_observations(raw_df, *, source_sha256, source_sheet='Sheet1',
                             source_rows=None):
    """Return a reversible daily-cohort candidate and complete source audit.

    Approved D03 rule: retain all valid source contributions, even exact matches;
    one date/symbol/warehouse/production-year cohort, no inferred intraday order.
    Missing prices remain unknown. Inputs are never changed in place.
    """
    missing = set(COLUMN_MAPPING) - set(raw_df)
    if missing:
        raise ValueError(f'Missing source columns: {sorted(missing)}')
    extra = set(raw_df) - set(COLUMN_MAPPING)
    if extra:
        raise ValueError(f'Unexpected source columns require identity review: {sorted(extra)}')
    rows = list(range(2, len(raw_df) + 2)) if source_rows is None else list(source_rows)
    if (len(rows) != len(raw_df) or len(set(rows)) != len(rows)
            or any(not isinstance(r, Integral) or isinstance(r, bool) or r < 2 for r in rows)):
        raise ValueError('source rows must be unique Excel row integers >= 2')
    if not re.fullmatch(r'[0-9a-fA-F]{64}', source_sha256):
        raise ValueError('source_sha256 must identify the exact input bytes')
    source_sha256 = source_sha256.lower()
    raw = raw_df.reset_index(drop=True).copy(deep=True)
    d = raw.rename(columns=COLUMN_MAPPING).copy()
    d['source_row'] = rows
    d['source_record_id'] = [f'{source_sha256}:{source_sheet}:{r}' for r in rows]
    d['raw_record_json'] = [_json({c: _source_value(v) for c, v in r.items()})
                            for r in raw.to_dict('records')]
    d['exact_match'] = raw.duplicated(keep=False)
    d['reason'] = ''
    d['status'] = 'REJECTED'
    d['observation_id'] = ''
    d['instrument_id'] = ''

    def reject(mask, reason):
        d.loc[mask, 'reason'] += reason + '; '

    for column in ['symbol', 'warehouse', 'production_year', 'trade_date',
                   'description', 'commodity_name']:
        absent = d[column].isna() | d[column].astype(str).str.strip().str.lower().isin(
            ['', 'nan', 'nat', 'none'])
        reject(absent, f'missing {column}')
    for column in ['symbol', 'warehouse', 'description', 'commodity_name']:
        d[column] = d[column].map(lambda v: ' '.join(str(v).split()) if pd.notna(v) else '')
    d['symbol'] = d['symbol'].str.upper()
    d['warehouse'] = d['warehouse'].replace({'SarisCoffee': 'Addis Ababa (Saris)'})
    d['trade_date'] = pd.to_datetime(d['trade_date'].map(_date_only))
    reject(d['trade_date'].isna(), 'invalid or non-date trade_date')
    original_price_missing = raw['Closing Price Birr per feresula'].isna()
    for column in ['production_year', 'volume_ton', 'closing_price_birr']:
        d[column] = pd.to_numeric(d[column], errors='coerce')
    years = d['production_year']
    reject(~np.isfinite(years) | (years <= 0) | (years % 1 != 0), 'invalid production_year')
    reject(~np.isfinite(d['volume_ton']) | (d['volume_ton'] <= 0), 'invalid volume_ton')
    reject(~original_price_missing & (~np.isfinite(d['closing_price_birr'])
           | (d['closing_price_birr'] <= 0)), 'invalid non-null closing_price_birr')
    parsed = [parse_coffee_description(r.description, r.warehouse) for r in d.itertuples()]
    d[DOMAIN_COLUMNS] = pd.DataFrame(parsed, columns=DOMAIN_COLUMNS, index=d.index)
    finite_volume = d['volume_ton'].where(np.isfinite(d['volume_ton']), 0)
    valid_value = (np.isfinite(d['closing_price_birr']) & (d['closing_price_birr'] > 0)
                   & np.isfinite(d['volume_ton']) & (d['volume_ton'] > 0))
    with np.errstate(over='ignore', invalid='ignore'):
        source_values = d['closing_price_birr'] * d['volume_ton'] * FERESULAS_PER_TON
    nonfinite_value = valid_value & ~np.isfinite(source_values)
    reject(nonfinite_value, 'nonfinite derived known trade value')
    d['known_source_value_birr'] = source_values.where(valid_value & ~nonfinite_value, 0)
    result = []
    for identity, group in d[d.reason.eq('')].groupby(IDENTITY_COLUMNS, sort=True):
        # Source-row sorting is solely for reproducible ledger serialization.
        group = group.sort_values('source_row')
        conflicts = [c for c in ['description', 'commodity_name'] + DOMAIN_COLUMNS
                     if group[c].nunique(dropna=False) != 1]
        if conflicts:
            reject(d.index.isin(group.index), 'conflicting cohort metadata: ' + ','.join(conflicts))
            continue
        date, symbol, warehouse, year = identity
        instrument = _json([symbol, warehouse, int(year)])
        observation = _json([date.date().isoformat(), symbol, warehouse, int(year)])
        volume = math.fsum(group.volume_ton)
        complete = bool(group.closing_price_birr.notna().all())
        price = (math.fsum(group.closing_price_birr * group.volume_ton) / volume
                 if complete else np.nan)
        first = group.iloc[0]  # all metadata was checked for equality above
        row = {c: first[c] for c in ['commodity_name', 'description'] + DOMAIN_COLUMNS}
        row.update(dict(zip(IDENTITY_COLUMNS, [date, symbol, warehouse, int(year)])))
        row.update({
            'closing_price_birr': price, 'volume_ton': volume,
            'price_birr_per_kg': price / 17.0,
            'volume_feresula': volume * FERESULAS_PER_TON,
            'trade_value_birr': volume * FERESULAS_PER_TON * price,
            'instrument_id': instrument, 'observation_id': observation,
            'source_file_sha256': source_sha256, 'source_sheet': source_sheet,
            'source_count': len(group), 'source_record_ids': _json(group.source_record_id.tolist()),
            'price_complete': complete,
            'price_basis': 'reported_close' if len(group) == 1 else 'volume_weighted_reported_close',
            'known_trade_value_birr': _finite_known_sum(group.known_source_value_birr),
            'unknown_price_volume_ton': math.fsum(group.loc[group.closing_price_birr.isna(), 'volume_ton']),
            'year': date.year, 'month': date.month, 'day': date.day,
            'day_of_week': date.dayofweek, 'quarter': date.quarter,
            'is_month_start': int(date.is_month_start), 'is_month_end': int(date.is_month_end),
            'is_harvest_season': int(date.month in [10, 11, 12, 1, 2]),
        })
        for field in ['volume_ton', 'volume_feresula', 'known_trade_value_birr'] + (
                ['closing_price_birr', 'price_birr_per_kg', 'trade_value_birr'] if complete else []):
            if not math.isfinite(row[field]):
                raise ValueError(f'Nonfinite aggregated {field}; no candidate written')
        result.append(row)
        d.loc[group.index, 'status'] = 'AGGREGATED' if len(group) > 1 else 'RETAINED'
        d.loc[group.index, 'observation_id'] = observation
        d.loc[group.index, 'instrument_id'] = instrument
    candidate = pd.DataFrame(result, columns=CANDIDATE_COLUMNS)
    candidate = candidate.sort_values(IDENTITY_COLUMNS).reset_index(drop=True)
    accepted = d.status.ne('REJECTED')
    output_volume = math.fsum(candidate.volume_ton)
    output_known_value = _finite_known_sum(candidate.known_trade_value_birr)
    rejected_volume = math.fsum(finite_volume[~accepted])
    rejected_known_value = _finite_known_sum(d.loc[~accepted, 'known_source_value_birr'])
    grouped_values = {obs: group.known_source_value_birr.tolist()
                      for obs, group in d[accepted].groupby('observation_id', sort=False)}
    value_groups = [grouped_values[obs] for obs in candidate.observation_id]
    value_groups.append(d.loc[~accepted, 'known_source_value_birr'].tolist())
    reconciliation = reconcile_known_value_groups(
        value_groups, candidate.known_trade_value_birr.tolist() + [rejected_known_value])
    summary = {
        'policy': 'daily_symbol_warehouse_production_year_v1',
        'identity_columns': IDENTITY_COLUMNS, 'source_file_sha256': source_sha256,
        'source_sheet': source_sheet, 'input_rows': len(raw),
        'candidate_rows': len(candidate), 'represented_source_rows': int(accepted.sum()),
        'rejected_rows': int((~accepted).sum()), 'confirmed_duplicates_removed': 0,
        'exact_match_excess_rows': int(raw.duplicated().sum()),
        'aggregated_groups': int(candidate.source_count.gt(1).sum()),
        'aggregated_source_rows': int(d.status.eq('AGGREGATED').sum()),
        'retained_singleton_rows': int(d.status.eq('RETAINED').sum()),
        'input_volume_ton': math.fsum(finite_volume), 'candidate_volume_ton': output_volume,
        'rejected_volume_ton': rejected_volume,
        'unquantifiable_volume_rows': int((~np.isfinite(d.volume_ton)).sum()),
        'volume_difference_ton': output_volume + rejected_volume - math.fsum(finite_volume),
        'known_source_value_etb': _finite_known_sum(d.known_source_value_birr),
        'candidate_known_value_etb': output_known_value,
        'rejected_known_value_etb': rejected_known_value,
        'known_value_difference_etb': math.fsum([output_known_value, rejected_known_value,
                                              -_finite_known_sum(d.known_source_value_birr)]),
        'unknown_price_source_rows': int((original_price_missing & accepted).sum()),
        'unknown_price_volume_ton': math.fsum(candidate.unknown_price_volume_ton),
        'incomplete_price_observations': int((~candidate.price_complete.astype(bool)).sum()),
        'total_economic_value': 'unknown whenever source prices are missing',
        'nonfinite_derived_value_rows': int(nonfinite_value.sum()),
        'known_value_reconciliation': reconciliation,
    }
    assert not candidate.duplicated(IDENTITY_COLUMNS).any()
    assert summary['represented_source_rows'] == sum(candidate.source_count)
    assert math.isclose(summary['volume_difference_ton'], 0, abs_tol=1e-8)
    # Per-partition correctly rounded Decimal checks above replace the unsafe
    # fixed-cent assertion on rounded global totals. Keep the raw residual as
    # historical audit metadata, not as an independently exact financial total.
    audit = {'summary': summary,
             'source_rows': d.sort_values('source_row').reset_index(drop=True),
             'observations': candidate[['observation_id', 'instrument_id', 'source_count',
                         'source_record_ids', 'price_complete', 'known_trade_value_birr',
                         'unknown_price_volume_ton']].copy()}
    return candidate, audit


def load_raw_source(input_file):
    """Load exact raw headers from XLSX or CSV, without filling unknown values.

    CSV source-row numbers identify logical records (header=1), not physical
    lines when quoted fields span lines. CSV is a provenance namespace, not an
    invented Excel sheet. Literal NA strings are retained; empty cells are null.
    """
    source = Path(input_file).resolve()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    text = {c: str for c in ['Symbol', 'Warehouse', 'Description', 'Commodity Name']}
    options = dict(dtype=text, keep_default_na=False, na_values=[''])
    if source.suffix.lower() == '.csv':
        raw = pd.read_csv(source, float_precision='round_trip', **options)
        sheet = 'CSV'
    elif source.suffix.lower() == '.xlsx':
        with pd.ExcelFile(source) as workbook:
            sheet = workbook.sheet_names[0]
            raw = pd.read_excel(workbook, sheet_name=sheet, **options)
    else:
        raise ValueError('Raw input must be .xlsx or .csv with the eight original headers')
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise RuntimeError('Input changed while reading; no candidate written')
    return raw, sheet, digest


def preprocess_ecx_data(input_file, output_csv=None, *, audit_dir=None):
    """Build approved D03 candidate; never overwrite an existing output or input.

    Existing live clean/features/models stay on old semantics until separately
    validated migration. This wrapper intentionally no longer forward-fills prices.
    """
    source = Path(input_file).resolve()
    if output_csv is not None and Path(output_csv).resolve() == source:
        raise ValueError('output cannot overwrite the input')
    destinations = [] if output_csv is None else [Path(output_csv)]
    if audit_dir is not None:
        destinations += [Path(audit_dir) / name for name in
                         ['summary.json', 'source_rows.csv', 'observations.csv']]
    for path in destinations:
        if path.exists():
            raise FileExistsError(f'Refusing overwrite: {path}; use a fresh candidate directory')
    raw, sheet, digest = load_raw_source(source)
    candidate, audit = build_daily_observations(raw, source_sha256=digest, source_sheet=sheet)
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise RuntimeError('Input changed while reading; no candidate written')
    if output_csv is not None:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        candidate.to_csv(output_csv, index=False, mode='x')
    if audit_dir is not None:
        folder = Path(audit_dir)
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / 'summary.json').open('x', encoding='utf-8') as handle:
            json.dump(audit['summary'], handle, indent=2, allow_nan=False)
            handle.write('\n')
        audit['source_rows'].to_csv(folder / 'source_rows.csv', index=False, mode='x')
        audit['observations'].to_csv(folder / 'observations.csv', index=False, mode='x')
    return candidate


if __name__ == '__main__':
    import argparse
    from src.paths import PATHS
    parser = argparse.ArgumentParser(description='Generate D03 candidate only; no live data promotion')
    parser.add_argument('--input', default=PATHS.raw_workbook)
    parser.add_argument('--output', default=PATHS.validation/'D03/generated/candidate.csv')
    parser.add_argument('--audit-dir', default=PATHS.validation/'D03/generated/audit')
    args = parser.parse_args()
    frame = preprocess_ecx_data(args.input, args.output, audit_dir=args.audit_dir)
    print(f'Wrote {len(frame):,} candidate observations; existing datasets/models unchanged.')
