"""D03 contract regressions: provenance, cohort identity and conservation."""
import json

import numpy as np
import pandas as pd
import pytest

from src.data_preprocessing import build_daily_observations, preprocess_ecx_data


HASH = "a" * 64


def records(*changes):
    base = {
        "Trade Date": "2025-01-02", "Commodity Name": "Local Coffee",
        "Description": "Local Washed Sidama 2", "Symbol": "LWSD2",
        "Closing Price Birr per feresula": 3400.0, "Trade Volume in Ton": 1.0,
        "Warehouse": "Hawassa", "Production Year": 2017,
    }
    return pd.DataFrame([{**base, **change} for change in (changes or ({},))])


def build(frame, **kwargs):
    return build_daily_observations(frame, source_sha256=HASH, **kwargs)


def test_exact_matches_retain_both_contributions_without_claiming_error():
    candidate, audit = build(records({}, {}))
    assert len(candidate) == 1
    assert candidate.iloc[0].volume_ton == 2.0
    assert candidate.iloc[0].source_count == 2
    assert audit["summary"]["confirmed_duplicates_removed"] == 0
    assert audit["summary"]["exact_match_excess_rows"] == 1
    assert len(audit["source_rows"]) == 2
    assert audit["source_rows"].source_record_id.nunique() == 2
    assert audit["source_rows"].status.eq("AGGREGATED").all()


def test_same_day_distinct_prices_are_weighted_and_reconciled():
    candidate, audit = build(records({}, {
        "Closing Price Birr per feresula": 6800.0, "Trade Volume in Ton": 3.0}))
    assert len(candidate) == 1
    assert candidate.iloc[0].closing_price_birr == 5950.0
    assert candidate.iloc[0].volume_ton == 4.0
    assert candidate.iloc[0].trade_value_birr == pytest.approx(4 * 5950 * 1000 / 17)
    assert audit["summary"]["volume_difference_ton"] == pytest.approx(0)
    assert audit["summary"]["known_value_difference_etb"] == pytest.approx(0)
    assert audit["summary"]["exact_match_excess_rows"] == 0


@pytest.mark.parametrize("field,value", [("Warehouse", "Dilla"), ("Production Year", 2018)])
def test_different_lot_attributes_remain_separate_instruments(field, value):
    candidate, _ = build(records({}, {field: value}))
    assert len(candidate) == 2
    assert candidate.instrument_id.nunique() == 2
    assert candidate.observation_id.nunique() == 2
    assert candidate.source_count.eq(1).all()


@pytest.mark.parametrize("field", ["Trade Date", "Symbol", "Warehouse", "Production Year"])
@pytest.mark.parametrize("value", [None, "   "])
def test_missing_identity_quarantined_with_original_row(field, value):
    candidate, audit = build(records({}, {field: value}))
    assert len(candidate) == 1
    rejected = audit["source_rows"].query("status == 'REJECTED'")
    assert len(rejected) == 1
    assert rejected.iloc[0].source_row == 3
    assert rejected.iloc[0].reason
    assert audit["summary"]["rejected_rows"] == 1
    assert audit["summary"]["rejected_volume_ton"] == 1.0


def test_missing_identity_column_fails_before_writing():
    with pytest.raises(ValueError, match="Warehouse"):
        build(records().drop(columns="Warehouse"))


def test_deterministic_aggregation_and_ids_with_explicit_source_rows():
    original = records({}, {"Closing Price Birr per feresula": 6800},
                       {"Production Year": 2018})
    before = original.copy(deep=True)
    first, audit_a = build(original, source_rows=[2, 3, 4])
    second, audit_b = build(original.iloc[[2, 0, 1]], source_rows=[4, 2, 3])
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(audit_a["source_rows"], audit_b["source_rows"])
    pd.testing.assert_frame_equal(original, before)


def test_missing_price_keeps_volume_and_does_not_impute_from_same_day():
    candidate, audit = build(records({}, {"Closing Price Birr per feresula": np.nan}))
    row = candidate.iloc[0]
    assert row.volume_ton == 2.0
    assert not row.price_complete
    assert pd.isna(row.closing_price_birr)
    assert pd.isna(row.trade_value_birr)
    assert row.known_trade_value_birr == pytest.approx(3400 * 1000 / 17)
    assert row.unknown_price_volume_ton == 1.0
    assert audit["summary"]["rejected_rows"] == 0


def test_conflicting_classification_is_quarantined_not_arbitrarily_selected():
    candidate, audit = build(records({}, {"Description": "Local Unwashed Jimma 5"}))
    assert candidate.empty
    assert audit["source_rows"].status.eq("REJECTED").all()
    assert audit["source_rows"].reason.str.contains("conflicting").all()
    assert audit["summary"]["rejected_volume_ton"] == 2


@pytest.mark.parametrize("field,value", [
    ("Trade Volume in Ton", 0), ("Trade Volume in Ton", -1),
    ("Trade Volume in Ton", np.nan), ("Trade Volume in Ton", np.inf),
    ("Closing Price Birr per feresula", -1),
    ("Closing Price Birr per feresula", np.inf), ("Production Year", 2017.5),
])
def test_unusable_values_are_rejected_with_reason(field, value):
    candidate, audit = build(records({}, {field: value}))
    assert len(candidate) == 1
    assert audit["source_rows"].status.eq("REJECTED").sum() == 1


def test_valid_observations_and_lineage_all_preserved():
    candidate, audit = build(records({}, {"Trade Date": "2025-01-03"},
                                    {"Symbol": "LWYC1"}))
    assert len(candidate) == 3
    assert not candidate.duplicated(["trade_date", "instrument_id"]).any()
    assert candidate.source_count.sum() == 3
    all_ids = [item for group in candidate.source_record_ids for item in json.loads(group)]
    assert set(all_ids) == set(audit["source_rows"].source_record_id)
    assert audit["summary"]["input_rows"] == 3
    assert audit["summary"]["represented_source_rows"] == 3


def test_wrapper_writes_candidate_and_audit_but_refuses_overwrite(tmp_path):
    source = tmp_path / "source.xlsx"
    output = tmp_path / "candidate.csv"
    audit_path = tmp_path / "audit"
    records({}, {}).to_excel(source, index=False)
    original = source.read_bytes()
    result = preprocess_ecx_data(source, output, audit_dir=audit_path)
    assert len(result) == 1
    assert source.read_bytes() == original
    assert pd.read_csv(output).source_count.sum() == 2
    assert (audit_path / "summary.json").exists()
    assert len(pd.read_csv(audit_path / "source_rows.csv")) == 2
    with pytest.raises(FileExistsError):
        preprocess_ecx_data(source, output, audit_dir=audit_path)
    with pytest.raises(ValueError, match="input"):
        preprocess_ecx_data(source, source)


def test_source_row_ids_must_be_unique():
    with pytest.raises(ValueError, match="source rows"):
        build(records({}, {}), source_rows=[2, 2])


def test_intraday_time_is_not_silently_truncated_into_an_order():
    candidate, audit = build(records({}, {"Trade Date": "2025-01-02 11:30:00"}))
    assert len(candidate) == 1
    assert audit["source_rows"].query("status == 'REJECTED'").iloc[0].reason


def test_all_rejected_has_defined_schema_and_conservation():
    candidate, audit = build(records({"Warehouse": None}))
    assert candidate.empty
    assert audit["summary"]["rejected_volume_ton"] == 1.0
    assert audit["summary"]["volume_difference_ton"] == 0


def test_empty_input_has_defined_schema():
    candidate, audit = build(records().iloc[:0])
    assert candidate.empty
    assert {"observation_id", "instrument_id", "source_count"} <= set(candidate)
    assert audit["summary"]["input_rows"] == 0
