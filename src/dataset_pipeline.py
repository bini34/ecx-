"""D06 immutable, manifest-backed datasets; no training or legacy replacement.

Run from root: scripts/python.ps1 -m src.dataset_pipeline --version ecx-d06-v1
"""
# Direct CLI startup only; normal imports never mutate sys.path.
if __name__ == '__main__' and __package__ in (None, ''):
    import sys
    from pathlib import Path as _BootstrapPath
    sys.path.insert(0,str(_BootstrapPath(__file__).resolve().parents[1]))

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version as package_version
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd

from src.data_preprocessing import build_daily_observations, load_raw_source
from src.feature_engineering import CUTOFF, engineer_features
from src.target_preparation import MODEL_INPUT_COLUMNS, build_targets
from src.models.temporal_split import DEFAULT_CUTOFF, temporal_split

from src.paths import PROJECT_ROOT as ROOT, PATHS
SCHEMA_VERSION = 'ecx.daily-causal-targets.v1'
NULL_TOKEN = '__ECX_NULL__'
CODE_FILES = ['src/dataset_pipeline.py', 'src/data_preprocessing.py',
              'src/feature_engineering.py', 'src/target_preparation.py',
              'src/models/temporal_split.py', 'requirements.lock.txt']
LIMITATIONS = [
    'ECX supplier claim is owner-reported; export authenticity, rights and authoritative units unverified.',
    'Actual publication/receipt/revision timestamps unknown; observation-date after-close convention only.',
    'Daily reported-close proxy is not an authenticated executable price or official VWAP.',
    'Six unconfirmed duplicate pairs retain all contributions under approved D03 policy.',
    'Sparse cohorts, irregular next-observation horizons, and test-only instruments limit coverage.',
    'Legacy datasets/models/UI/trading are incompatible; no training or consumer migration performed.',
    'Financial reconciliation verifies binary computed ledger values, not source measurement precision.',
]
PURPOSES = {
    'daily': 'Approved D03 daily cohorts; all accepted source contributions retained',
    'features': 'D04 causal feature-only observations; retain warm-up exclusions',
    'targets': 'D05 supervised table with all feature context and future evaluation metadata',
    'train': 'M01 eligible pre-cutoff feature/target rows; not yet trained',
    'test': 'M01 eligible post-cutoff evaluation rows; not an untouched new holdout',
    'excluded': 'All excluded observation rows with nonexclusive split reasons',
    'purged': 'Subset of excluded: jointly eligible rows purged for crossing training cutoff',
    'source_rows': 'Full source ledger including rejected raw payloads and reasons',
    'source_observations': 'Source-to-observation contribution/aggregation map',
    'eda_summary': 'Retrospective descriptive statistics, not model features',
    'eda_yearly': 'Retrospective yearly observation/volume/known-value summary',
    'eda_origin': 'Retrospective parser-origin summary, not official source classifications',
    'eda_grade': 'Retrospective parsed-grade summary, not an authenticated quality hierarchy',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def schema_for(frame):
    for c in frame.select_dtypes(include='object'):
        if frame[c].eq(NULL_TOKEN).any():
            raise ValueError(f'Reserved null token collision in {c}')
    return {c: str(frame[c].dtype) for c in frame}


def read_export(path, schema):
    """Restore declared types; preserve empty strings and explicit unknowns."""
    path = Path(path)
    options = dict(keep_default_na=False, na_values=[NULL_TOKEN],
                   dtype={c: str for c, dtype in schema.items() if dtype == 'object'})
    if path.suffix == '.csv':
        d = pd.read_csv(path, float_precision='round_trip', **options)
    elif path.suffix == '.xlsx':
        d = pd.read_excel(path, **options)
    else:
        raise ValueError('Dataset export must be CSV or XLSX')
    if list(d) != list(schema):
        raise ValueError('Export schema/order disagrees with manifest')
    for c, dtype in schema.items():
        if dtype.startswith('datetime64'):
            d[c] = pd.to_datetime(d[c], errors='raise')
        elif dtype == 'bool':
            if not d[c].isin([True, False, 'True', 'False']).all():
                raise ValueError(f'Invalid boolean export: {c}')
            d[c] = d[c].map({True: True, False: False, 'True': True, 'False': False}).astype(bool)
        elif dtype != 'object':
            d[c] = d[c].astype(dtype)
    return d


def verify_roundtrip(expected, loaded, *, xlsx=False):
    """CSV is exact; XLSX native numbers allow at most eight binary64 ULPs.

    Null masks, text/identity/date/bool/integer values and zero masks are exact.
    No absolute tolerance can convert a small nonzero observation to zero.
    """
    if list(expected) != list(loaded) or len(expected) != len(loaded):
        raise ValueError('Export rows/schema changed')
    for c in expected:
        a, b = expected[c].reset_index(drop=True), loaded[c].reset_index(drop=True)
        if not a.isna().equals(b.isna()):
            raise ValueError(f'Export missingness changed: {c}')
        if pd.api.types.is_float_dtype(a):
            mask = a.notna()
            av, bv = a[mask].to_numpy(), b[mask].to_numpy()
            if not (np.isfinite(av).all() and np.isfinite(bv).all()):
                raise ValueError(f'Nonfinite export: {c}')
            bounds = np.array([8 * math.ulp(float(v)) for v in av]) if xlsx else np.zeros(len(av))
            if not np.array_equal(av == 0, bv == 0) or np.any(np.abs(av-bv) > bounds):
                raise ValueError(f'Export numerical precision changed: {c}')
        else:
            try:
                pd.testing.assert_series_equal(a[a.notna()].reset_index(drop=True),
                    b[b.notna()].reset_index(drop=True), check_dtype=False, check_names=False)
            except AssertionError as exc:
                raise ValueError(f'Export values changed: {c}') from exc


def canonicalize_xlsx(path):
    """ZIP clocks/core edit clocks are technical fixed metadata, not source times.

    Actual generation time is recorded truthfully in the separate manifest.
    Canonical ZIP order/times allow reproducible workbook byte hashes.
    """
    payload = io.BytesIO()
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(payload, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as dest:
        for name in sorted(source.namelist()):
            data = source.read(name)
            if name == 'docProps/core.xml':
                tree = ET.fromstring(data)
                for field in ('created', 'modified'):
                    node = tree.find('{http://purl.org/dc/terms/}' + field)
                    if node is not None:
                        node.text = '2000-01-01T00:00:00Z'
                data = ET.tostring(tree, encoding='utf-8')
            info = zipfile.ZipInfo(name, date_time=(2000, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            dest.writestr(info, data)
    Path(path).write_bytes(payload.getvalue())


def export_frame(folder, name, frame, *, xlsx=True):
    frame = frame.reset_index(drop=True)
    schema = schema_for(frame)
    files = {}
    csv = folder / (name + '.csv')
    frame.to_csv(csv, index=False, na_rep=NULL_TOKEN, float_format='%.17g',
                 date_format='%Y-%m-%d', lineterminator='\n', mode='x')
    verify_roundtrip(frame, read_export(csv, schema))
    files[csv.name] = sha(csv)
    if xlsx:
        excel = folder / (name + '.xlsx')
        # Existing locked pandas/openpyxl stack; machine-readable data exports,
        # no formulas, model fitting, styling framework or new runtime dependency.
        with pd.ExcelWriter(excel, engine='openpyxl', date_format='YYYY-MM-DD', datetime_format='YYYY-MM-DD') as writer:
            frame.to_excel(writer, sheet_name='data', index=False, na_rep=NULL_TOKEN)
            sheet = writer.sheets['data']
            # Raw strings remain strings, including a source value beginning '='.
            for col, dtype in enumerate(schema.values(), start=1):
                if dtype == 'object':
                    for row in range(2, len(frame) + 2):
                        cell = sheet.cell(row, col)
                        if cell.value is not None:
                            cell.data_type = 's'
        canonicalize_xlsx(excel)
        verify_roundtrip(frame, read_export(excel, schema), xlsx=True)
        files[excel.name] = sha(excel)
    return dict(records=len(frame), schema=schema, missing_counts={c: int(v) for c, v in frame.isna().sum().items()},
                files=files, csv_exact_roundtrip=True, xlsx_max_ulps=8 if xlsx else None)


def build_frames(input_file, *, cutoff=DEFAULT_CUTOFF, evaluation_end=None):
    raw, sheet, digest = load_raw_source(input_file)
    daily, audit = build_daily_observations(raw, source_sha256=digest, source_sheet=sheet)
    if daily.empty:
        reasons = audit['source_rows'].reason.value_counts().to_dict()
        raise ValueError(f'No usable observations; rejected source reasons: {reasons}')
    features = engineer_features(daily)
    targets = build_targets(features)
    split = temporal_split(targets, cutoff=cutoff, evaluation_end=evaluation_end)
    excluded = split.audit[split.audit.split_partition.eq('excluded')]
    purged = excluded[excluded.feature_target_eligible & excluded.split_exclusion_reasons.str.contains(
        'training_target_at_or_after_cutoff', regex=False)]
    ledger = audit['source_rows'].copy()
    # Invalid numeric values remain explicit audit TEXT, never exported as model
    # numbers or silently changed to zero. raw_record_json preserves the payload.
    for c in ledger.select_dtypes(include='number'):
        bad = ledger[c].notna() & ~np.isfinite(ledger[c])
        if bad.any():
            if not ledger.loc[bad, 'status'].eq('REJECTED').all():
                raise ValueError('A nonfinite source value escaped rejection')
            ledger[c] = ledger[c].map(lambda v: format(float(v), '.17g') if pd.notna(v) else np.nan)
    frames = dict(daily=daily, features=features, targets=targets,
        train=split.train, test=split.test, excluded=excluded, purged=purged,
        source_rows=ledger, source_observations=audit['observations'])
    # Retrospective EDA tables only; not predictive features or model results.
    frames['eda_summary'] = daily[['closing_price_birr','price_birr_per_kg','volume_ton',
                                  'volume_feresula','trade_value_birr']].describe().T.rename_axis('field').reset_index()
    frames['eda_yearly'] = daily.groupby('year', as_index=False).agg(
        observation_count=('observation_id', 'size'), volume_ton=('volume_ton','sum'),
        known_value_birr=('known_trade_value_birr','sum'), unknown_price_volume_ton=('unknown_price_volume_ton','sum'),
        average_reported_close=('closing_price_birr','mean'))
    frames['eda_origin'] = daily.groupby('origin', as_index=False).agg(
        observation_count=('observation_id','size'), volume_ton=('volume_ton','sum'),
        known_value_birr=('known_trade_value_birr','sum'), average_reported_close=('closing_price_birr','mean'))
    frames['eda_grade'] = daily.groupby('grade', as_index=False).agg(
        observation_count=('observation_id','size'), average_reported_close=('closing_price_birr','mean'),
        median_reported_close=('closing_price_birr','median'), std_reported_close=('closing_price_birr','std'))
    return frames, audit, sheet, digest


def generate_dataset(input_file, output_root, dataset_version, *, cutoff=DEFAULT_CUTOFF,
                     evaluation_end=None, xlsx=True):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}', dataset_version):
        raise ValueError('Version must be a simple nonempty directory label')
    output_root = Path(output_root).resolve()
    destination = output_root / dataset_version
    if destination.exists():
        raise FileExistsError(f'Immutable dataset version already exists: {destination}')
    output_root.mkdir(parents=True, exist_ok=True)
    generated = datetime.now(timezone.utc).isoformat()
    source = Path(input_file).resolve()
    code = {name: sha(ROOT / name) for name in CODE_FILES}
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    runtime = {p: package_version(p) for p in ['pandas','numpy','openpyxl']}
    frames, audit, sheet, digest = build_frames(source, cutoff=cutoff, evaluation_end=evaluation_end)
    identity = dict(schema_version=SCHEMA_VERSION, source_sha256=digest, source_namespace=sheet,
                    source_code_sha256=code, cutoff=str(pd.Timestamp(cutoff).date()),
                    evaluation_end=None if evaluation_end is None else str(pd.Timestamp(evaluation_end).date()), xlsx=xlsx,
                    runtime=runtime)
    dataset_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    with tempfile.TemporaryDirectory(prefix='.'+dataset_version+'-', dir=output_root) as tmp:
        folder = Path(tmp)
        artifacts = {name: export_frame(folder, name, frame, xlsx=xlsx)
                     for name, frame in frames.items()}
        for name, spec in artifacts.items():
            spec['purpose'] = PURPOSES[name]
        write_json(folder / 'preprocessing_summary.json', audit['summary'])
        manifest = dict(dataset_version=dataset_version, dataset_id=dataset_id,
            generated_at_utc=generated, source_git_commit=commit, schema_version=SCHEMA_VERSION,
            source=dict(path=source.name, sha256=digest, namespace=sheet), source_code_sha256=code,
            runtime=runtime,
            model_input_allowlist=list(MODEL_INPUT_COLUMNS), instrument_identity=['symbol','warehouse','production_year'],
            observation_identity=['trade_date','symbol','warehouse','production_year'],
            observation_date_range=[str(frames['daily'].trade_date.min().date()), str(frames['daily'].trade_date.max().date())],
            target_definition='Immediate next observed same-instrument cohort, including unpriced successor; never skip/fill',
            prediction_cutoff=CUTOFF, training_testing_cutoff=identity['cutoff'], evaluation_endpoint=identity['evaluation_end'],
            null_token=NULL_TOKEN, eligibility=dict(feature=int(frames['features'].feature_eligible.sum()),
                complete_labels=int(frames['targets'].target_available.sum()), joint=int(frames['targets'].feature_target_eligible.sum()),
                instruments=frames['daily'].instrument_id.nunique(), test_only_instruments=len(
                    set(frames['test'].instrument_id)-set(frames['train'].instrument_id))),
            artifacts=artifacts, reconciliation=audit['summary'], known_limitations=LIMITATIONS,
            metadata_policy='Generation timestamp/version label are run metadata; dataset_id and payload hashes identify reproducible content',
            source_state='Source Git commit plus exact code hashes; worktree may contain uncommitted D06 changes')
        manifest['auxiliary_files'] = {'preprocessing_summary.json': sha(folder / 'preprocessing_summary.json')}
        write_json(folder / 'manifest.json', manifest)
        if sha(source) != digest:
            raise RuntimeError('Source changed during generation; no version published')
        if any(sha(ROOT / name) != value for name, value in code.items()):
            raise RuntimeError('Generation code changed during generation; no version published')
        # Both resolved move targets stay in the explicitly selected output root.
        if folder.resolve().parent != output_root or destination.resolve().parent != output_root:
            raise ValueError('Version/staging directory escaped the output root')
        if destination.exists():
            raise FileExistsError('Another generator published this version; refusing replacement')
        os.rename(folder, destination)
    return destination


def load_versioned_dataset(folder, name='targets', *, format='csv'):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('Unsupported dataset schema version')
    spec = manifest['artifacts'][name]
    filename = name + '.' + format
    if filename not in spec['files'] or sha(folder / filename) != spec['files'][filename]:
        raise ValueError('Dataset file hash differs from manifest or format is not declared')
    result = read_export(folder / filename, spec['schema'])
    if len(result) != spec['records']:
        raise ValueError('Dataset record count differs from manifest')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=PATHS.raw_workbook)
    parser.add_argument('--output-root', type=Path, default=PATHS.versioned_datasets)
    parser.add_argument('--version', required=True)
    parser.add_argument('--cutoff', default=DEFAULT_CUTOFF)
    parser.add_argument('--evaluation-end')
    parser.add_argument('--csv-only', action='store_true')
    args = parser.parse_args()
    print(generate_dataset(args.input, args.output_root, args.version, cutoff=args.cutoff,
                           evaluation_end=args.evaluation_end, xlsx=not args.csv_only))


if __name__ == '__main__':
    main()
