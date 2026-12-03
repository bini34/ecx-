import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_preprocessing import load_raw_source, preprocess_ecx_data, CORE_COLUMNS
from src.dataset_pipeline import (NULL_TOKEN, export_frame, generate_dataset,
    load_versioned_dataset, read_export, schema_for, verify_roundtrip)


def raw():
    d = pd.DataFrame({'Trade Date': pd.date_range('2024-11-20', periods=45),
        'Commodity Name': 'Local Coffee', 'Description': 'Local Washed Sidama 2',
        'Symbol': 'LWSD2', 'Closing Price Birr per feresula': np.arange(3400., 3445.),
        'Trade Volume in Ton': 1.25, 'Warehouse': 'Hawassa', 'Production Year': 2017})
    unknown = d.iloc[[0]].assign(Warehouse='Dilla', **{'Closing Price Birr per feresula': np.nan})
    invalid = d.iloc[[0]].assign(Warehouse=None)
    return pd.concat([d, d.iloc[[0]], unknown, invalid], ignore_index=True)


def test_csv_xlsx_inputs_normalize_equivalently_without_changing_source(tmp_path):
    csv, excel = tmp_path/'raw.csv', tmp_path/'raw.xlsx'
    raw().to_csv(csv, index=False)
    raw().to_excel(excel, index=False)
    before = {p: p.read_bytes() for p in [csv, excel]}
    a = preprocess_ecx_data(csv, audit_dir=tmp_path/'a')
    b = preprocess_ecx_data(excel, audit_dir=tmp_path/'b')
    pd.testing.assert_frame_equal(a[CORE_COLUMNS + ['instrument_id','observation_id']],
                                 b[CORE_COLUMNS + ['instrument_id','observation_id']])
    assert a.closing_price_birr.isna().sum() == 1
    assert a.source_count.sum() == len(raw())-1
    assert a.source_sheet.eq('CSV').all()
    assert b.source_sheet.eq('Sheet1').all()
    for path, old in before.items():
        assert path.read_bytes() == old
    for folder in ['a','b']:
        audit = pd.read_csv(tmp_path/folder/'source_rows.csv')
        assert audit.status.eq('REJECTED').sum() == 1
        assert audit.loc[audit.status.eq('REJECTED'), 'reason'].str.len().gt(0).all()


def test_raw_literal_na_and_numeric_symbol_survive_csv_loading(tmp_path):
    source = tmp_path/'source.csv'
    raw().iloc[:1].assign(Symbol='001', Warehouse='NA').to_csv(source, index=False)
    loaded, namespace, digest = load_raw_source(source)
    assert loaded.Symbol.iloc[0] == '001' and loaded.Warehouse.iloc[0] == 'NA'
    assert namespace == 'CSV' and digest == hashlib.sha256(source.read_bytes()).hexdigest()


def test_rejected_nonfinite_raw_value_is_retained_as_explicit_audit_text(tmp_path):
    source = tmp_path/'raw.csv'
    bad = raw().iloc[[0]].assign(**{'Closing Price Birr per feresula': np.inf})
    pd.concat([raw(), bad], ignore_index=True).to_csv(source, index=False)
    folder = generate_dataset(source, tmp_path/'out', 'v1', xlsx=False)
    ledger = load_versioned_dataset(folder, 'source_rows')
    rejected = ledger[ledger.closing_price_birr.eq('inf')]
    assert len(rejected) == 1 and rejected.status.eq('REJECTED').all()
    assert rejected.reason.str.contains('invalid non-null closing_price_birr').all()
    assert np.isfinite(load_versioned_dataset(folder, 'daily').volume_ton).all()


@pytest.mark.parametrize('kind', ['missing','extra','wrong_extension'])
def test_bad_input_fails_before_any_version_is_published(tmp_path, kind):
    frame = raw()
    if kind == 'missing':
        frame = frame.drop(columns='Symbol')
    elif kind == 'extra':
        frame['unexpected'] = 1
    source = tmp_path/('raw.txt' if kind == 'wrong_extension' else 'raw.csv')
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError):
        generate_dataset(source, tmp_path/'out', 'v1', xlsx=False)
    assert not (tmp_path/'out/v1').exists()


def test_roundtrip_missingness_text_dates_and_extreme_precision(tmp_path):
    d = pd.DataFrame({'date': pd.to_datetime(['2025-01-01', None, '2025-01-03']),
        'price': [np.pi, np.nan, 1e-200], 'grade': ['001', '', '=source_text'],
        'nullable_id': ['A', None, 'NA'], 'eligible': [True, False, True],
        'horizon': pd.Series([1,None,999], dtype='Int64')})
    spec = export_frame(tmp_path, 'fixture', d)
    for ext in ['csv','xlsx']:
        reloaded = read_export(tmp_path/('fixture.'+ext), spec['schema'])
        verify_roundtrip(d, reloaded, xlsx=ext == 'xlsx')
        assert reloaded.grade.tolist() == ['001','','=source_text']


def test_roundtrip_guard_rejects_missingness_and_zero_conversion():
    d = pd.DataFrame({'x': [np.nan, 1e-100]})
    with pytest.raises(ValueError, match='missingness'):
        verify_roundtrip(d, pd.DataFrame({'x': [0., 1e-100]}), xlsx=True)
    with pytest.raises(ValueError, match='precision'):
        verify_roundtrip(d, pd.DataFrame({'x': [np.nan, 0.]}), xlsx=True)
    with pytest.raises(ValueError, match='null token'):
        schema_for(pd.DataFrame({'x': [NULL_TOKEN]}))


def test_two_independent_builds_have_equal_payload_hashes_and_verified_loaders(tmp_path):
    source = tmp_path/'raw.csv'
    raw().to_csv(source, index=False)
    a = generate_dataset(source, tmp_path/'a', 'v1')
    b = generate_dataset(source, tmp_path/'b', 'v1')
    ma = json.loads((a/'manifest.json').read_text())
    mb = json.loads((b/'manifest.json').read_text())
    assert ma['dataset_id'] == mb['dataset_id']
    assert ma['artifacts'] == mb['artifacts']
    assert ma['auxiliary_files'] == mb['auxiliary_files']
    assert len(load_versioned_dataset(a, 'daily')) == 46
    assert len(load_versioned_dataset(a, 'train')) > 0
    assert len(load_versioned_dataset(a, 'test')) > 0
    for name, entry in ma['artifacts'].items():
        for filename, digest in entry['files'].items():
            assert hashlib.sha256((a/filename).read_bytes()).hexdigest() == digest
        verify_roundtrip(load_versioned_dataset(a, name),
                         load_versioned_dataset(a, name, format='xlsx'), xlsx=True)
    with pytest.raises(FileExistsError):
        generate_dataset(source, tmp_path/'a', 'v1')
    with pytest.raises(ValueError):
        generate_dataset(source, tmp_path/'a', '../escape')
    (a/'train.csv').write_text('corrupt')
    with pytest.raises(ValueError, match='hash'):
        load_versioned_dataset(a, 'train')
