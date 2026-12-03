"""Approved Q01 numerical scope; integration poisoning test stays unchanged."""
from decimal import Decimal
import math

import numpy as np
import pandas as pd
import pytest

from src.data_preprocessing import build_daily_observations, reconcile_known_value_groups


def raw(price=3400., volume=1.):
    return pd.DataFrame({'Trade Date': ['2025-01-01'], 'Commodity Name': ['Local Coffee'],
        'Description': ['Local Washed Sidama 2'], 'Symbol': ['LWSD2'],
        'Warehouse': ['Hawassa'], 'Production Year': [2017],
        'Closing Price Birr per feresula': [price], 'Trade Volume in Ton': [volume]})


def test_normal_financial_values_reconcile_strictly():
    report = reconcile_known_value_groups([[200000., 600000.], [123.45]], [800000., 123.45])
    assert Decimal(report['exact_residual_etb']) == 0
    assert Decimal(report['rounding_bound_etb']) < Decimal('.01')
    with pytest.raises(ValueError, match='partition 0'):
        reconcile_known_value_groups([[200000., 600000.], [123.45]], [800000.01, 123.45])


def test_extreme_values_have_a_derived_rounding_bound():
    groups = [[1e20, 12345.], [200000.]]
    reported = [math.fsum(group) for group in groups]
    report = reconcile_known_value_groups(groups, reported)
    assert abs(Decimal(report['exact_residual_etb'])) <= Decimal(report['rounding_bound_etb'])
    assert Decimal(report['exact_source_etb']) == Decimal('100000000000000212345')
    assert Decimal(report['exact_residual_etb']) != 0  # representational rounding is exposed


@pytest.mark.parametrize('wrong', [0., 199999.99, 200001.])
def test_huge_accepted_total_cannot_hide_discrepant_rejected_partition(wrong):
    with pytest.raises(ValueError, match='partition 1'):
        reconcile_known_value_groups([[1e20], [200000.]], [1e20, wrong])


def test_compensating_partition_errors_cannot_cancel_globally():
    with pytest.raises(ValueError, match='partition 0'):
        reconcile_known_value_groups([[100.], [200.]], [101., 199.])


def test_one_representable_step_error_is_detected_at_extreme_scale():
    with pytest.raises(ValueError, match='partition 0'):
        reconcile_known_value_groups([[1e20]], [math.nextafter(1e20, math.inf)])


@pytest.mark.parametrize('bad', [math.inf, -math.inf, math.nan, -1.])
def test_nonfinite_and_negative_reconciliation_values_fail(bad):
    with pytest.raises(ValueError, match='finite nonnegative'):
        reconcile_known_value_groups([[bad]], [0.])
    with pytest.raises(ValueError, match='finite nonnegative'):
        reconcile_known_value_groups([[0.]], [bad])


def test_finite_inputs_with_unrepresentable_sum_are_rejected():
    with pytest.raises(ValueError, match='Nonfinite known-value total'):
        reconcile_known_value_groups([[1e308, 1e308]], [1e308])


def test_missing_price_is_not_converted_to_a_zero_price():
    d, audit = build_daily_observations(raw(np.nan), source_sha256='f' * 64)
    assert pd.isna(d.closing_price_birr.iloc[0])
    assert pd.isna(d.trade_value_birr.iloc[0])
    assert d.known_trade_value_birr.iloc[0] == 0  # known subtotal only
    assert audit['summary']['unknown_price_source_rows'] == 1
    assert audit['summary']['known_value_reconciliation']['exact_source_etb'] == '0'


@pytest.mark.parametrize('price,volume', [(math.inf, 1.), (3400., math.inf), (1e308, 1e308)])
def test_invalid_or_overflowed_source_values_are_explicitly_quarantined(price, volume):
    d, audit = build_daily_observations(raw(price, volume), source_sha256='f' * 64)
    assert d.empty
    assert audit['source_rows'].status.eq('REJECTED').all()
    assert audit['source_rows'].reason.str.len().gt(0).all()
    assert np.isfinite(audit['source_rows'].known_source_value_birr).all()
    if math.isfinite(price) and math.isfinite(volume):
        assert audit['summary']['nonfinite_derived_value_rows'] == 1
        assert 'nonfinite derived' in audit['source_rows'].reason.iloc[0]
