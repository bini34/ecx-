"""Small independent statistical references; no real estimator fitting."""
import math
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from src.models.statistical_analysis import (
    align_predictions, bootstrap_summary, calendar_blocks, compare_population, holm_adjust,
)


def saved_frame(n=80):
    dates = pd.date_range('2020-01-01', periods=n, freq='7D')
    actual = 100. + np.arange(n) % 3
    return pd.DataFrame(dict(
        observation_id=[f'observation-{i}' for i in range(n)], instrument_id=['cohort'] * n,
        symbol=['COFFEE'] * n, warehouse=['A'] * n, production_year=[2020] * n,
        feature_observation_date=dates, target_observation_date=pd.date_range('2020-01-02', periods=n, freq='7D'),
        target_horizon_calendar_days=[1] * n, closing_price_birr=actual + 2 + np.arange(n) % 5 / 10,
        target_price_t_plus_1=actual, seen_in_training=[True] * n,
        source_file_sha256=['a' * 64] * n, source_sheet=['Sheet1'] * n,
        source_count=[1] * n, source_record_ids=[f'row-{i}' for i in range(n)],
        prediction=actual + .3 * np.sin(np.arange(n)), evaluated=[True] * n,
        evaluation_exclusion_reasons=[''] * n))


def prepare(frame=None, frames=None):
    if frame is None:
        frame = saved_frame()
    windows = {'W': [str(frame.feature_observation_date.min().date()),
                     str(frame.target_observation_date.max().date() + timedelta(days=1))]}
    return align_predictions(frames or {'model': frame}, windows, {'W': 1}), windows


def compare(frame=None, **kwargs):
    population, windows = prepare(frame)
    return compare_population(population, windows, models=('model',), lengths={'W': 7},
                              iterations=199, seed=42, **kwargs)


def test_exact_alignment_reorders_by_id_and_preserves_lineage():
    frame = saved_frame()
    pop, _ = prepare(frames={'first': frame, 'second': frame.sample(frac=1, random_state=7)})
    assert np.array_equal(pop['first'], pop['second'])
    assert pop.source_record_ids.tolist() == frame.source_record_ids.tolist()
    assert len(pop) == len(frame)


@pytest.mark.parametrize('field,value', [
    ('instrument_id', 'wrong'), ('warehouse', 'wrong'), ('production_year', 1999),
    ('feature_observation_date', pd.Timestamp('2010-01-01')),
    ('target_observation_date', pd.Timestamp('2030-01-01')),
    ('target_price_t_plus_1', 999.), ('closing_price_birr', 999.),
    ('source_record_ids', 'other'), ('seen_in_training', False)])
def test_reject_metadata_mismatch(field, value):
    first = saved_frame()
    second = first.copy()
    second.loc[0, field] = value
    with pytest.raises(ValueError, match='Mismatched prediction metadata'):
        prepare(frames={'first': first, 'second': second})


def test_reject_different_id_population():
    frame = saved_frame()
    with pytest.raises(ValueError, match='Mismatched observation populations'):
        prepare(frames={'first': frame, 'second': frame.iloc[:-1]})


@pytest.mark.parametrize('change', ['duplicate', 'missing_id', 'missing_identity', 'missing_column', 'failed', 'exclusion'])
def test_invalid_or_failed_predictions_are_not_dropped(change):
    frame = saved_frame()
    if change == 'duplicate':
        frame.loc[1, 'observation_id'] = frame.loc[0, 'observation_id']
    elif change == 'missing_id':
        frame.loc[0, 'observation_id'] = None
    elif change == 'missing_identity':
        frame.loc[0, 'warehouse'] = None
    elif change == 'missing_column':
        frame = frame.drop(columns='instrument_id')
    elif change == 'failed':
        frame.loc[0, 'evaluated'] = False
    else:
        frame.loc[0, 'evaluation_exclusion_reasons'] = 'missing_prediction'
    with pytest.raises(ValueError):
        prepare(frame)


@pytest.mark.parametrize('column', ['prediction', 'target_price_t_plus_1', 'closing_price_birr', 'target_horizon_calendar_days'])
@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_reject_missing_and_nonfinite(column, value):
    frame = saved_frame()
    frame[column] = frame[column].astype(float)
    frame.loc[0, column] = value
    with pytest.raises(ValueError):
        prepare(frame)


def test_empty_population_rejected():
    frame = saved_frame().iloc[:0]
    with pytest.raises(ValueError, match='Empty'):
        align_predictions({'model': frame}, {'W': ['2020-01-01', '2021-01-01']}, {'W': 1})
    with pytest.raises(ValueError, match='Empty'):
        align_predictions({}, {}, {})


def test_calendar_blocks_group_common_dates_and_use_elapsed_days():
    frame = saved_frame(4)
    frame.loc[1, 'feature_observation_date'] = frame.loc[0, 'feature_observation_date']
    frame.loc[1, 'target_observation_date'] = frame.loc[0, 'target_observation_date']
    pop, windows = prepare(frame)
    layout = calendar_blocks(pop, windows, {'W': 7})[0]
    assert layout['codes'].tolist() == [0, 0, 2, 3]
    assert layout['block_row_counts'] == [2, 0, 1, 1]
    assert layout['nonempty_blocks'] == 3


def test_folds_cannot_overlap_or_have_crossing_targets():
    frame = saved_frame(4)
    with pytest.raises(ValueError, match='Overlapping'):
        align_predictions({'model': frame}, {'A': ['2020-01-01', '2021-01-01'],
            'B': ['2020-01-01', '2021-01-01']}, {'A': 1, 'B': 1})
    frame.loc[0, 'target_observation_date'] = pd.Timestamp('2022-01-01')
    frame.loc[0, 'target_horizon_calendar_days'] = 731
    with pytest.raises(ValueError, match='boundary'):
        align_predictions({'model': frame}, {'W': ['2020-01-01', '2021-01-01']}, {'W': 1})


def test_invalid_horizon_rejected():
    frame = saved_frame()
    frame.loc[0, 'target_horizon_calendar_days'] = 2
    with pytest.raises(ValueError, match='horizon'):
        prepare(frame)


@pytest.mark.parametrize('length', [0, -1, 1.5, True])
def test_invalid_block_length(length):
    pop, windows = prepare()
    with pytest.raises(ValueError, match='Block lengths'):
        calendar_blocks(pop, windows, {'W': length})


def test_identical_predictions_preserve_pairing_with_exact_zero_effect():
    frame = saved_frame()
    frame['prediction'] = frame.closing_price_birr
    report = compare(frame)['comparisons'][0]
    assert report['effects']['loss_benefit']['estimate'] == 0
    assert report['effects']['rmse_benefit']['descriptive_resampling_range'] == [0, 0]
    assert report['adjusted_pvalue'] is None
    assert 'Inference unavailable' in report['conclusion']
    assert bootstrap_summary(np.zeros(100), 0)['pvalue'] == 1


@pytest.mark.parametrize('good', [True, False])
def test_clear_synthetic_edges_have_correct_sign_and_conditional_language(good):
    frame = saved_frame()
    if not good:
        frame['prediction'] = frame.target_price_t_plus_1 + 4 + np.arange(len(frame)) % 7 / 10
    report = compare(frame)['comparisons'][0]
    effect = report['effects']['loss_benefit']
    assert (effect['estimate'] > 0) == good
    assert (effect['confidence_interval'][0] > 0) if good else (effect['confidence_interval'][1] < 0)
    assert 0 < effect['pvalue'] <= .05
    assert report['conclusion'] == 'Conditional evidence of ' + ('benefit' if good else 'harm')


def test_constant_nonzero_loss_differential_withholds_inference():
    frame = saved_frame()
    frame['closing_price_birr'] = frame.target_price_t_plus_1 + 2
    frame['prediction'] = frame.target_price_t_plus_1 + 1
    effect = compare(frame)['comparisons'][0]['effects']['loss_benefit']
    assert effect['estimate'] == 3
    assert effect['pvalue'] is None
    assert 'constant_nonzero_paired_loss' in effect['unavailable_reasons']


def test_independent_percentile_and_centered_null_reference():
    values = np.array([-2., -1., 0., 1., 2.])
    result = bootstrap_summary(values, 1.)
    assert result['confidence_interval'] == pytest.approx([-1.9, 1.9])
    assert result['pvalue'] == pytest.approx(5 / 6)
    unavailable = bootstrap_summary(values, 1., reasons=['insufficient'])
    assert unavailable['pvalue'] is None and unavailable['confidence_interval'] is None
    assert unavailable['descriptive_resampling_range'] == pytest.approx([-1.9, 1.9])


@pytest.mark.parametrize('values,expected', [([.01, .04, .03, .002], [.03, .06, .06, .008]),
    ([.01, None, None, None], [.04, None, None, None]), ([0., 1.], [0., 1.]), ([], [])])
def test_holm_independent_reference(values, expected):
    assert holm_adjust(values) == expected


@pytest.mark.parametrize('value', [-.1, 1.1, np.nan, np.inf])
def test_invalid_pvalues_rejected(value):
    with pytest.raises(ValueError):
        holm_adjust([value])


def test_seed_determinism_and_joint_model_resampling():
    frame = saved_frame()
    pop, windows = prepare(frames={'one': frame, 'two': frame.copy()})
    kwargs = dict(models=('one', 'two'), lengths={'W': 7}, iterations=101, seed=42)
    a = compare_population(pop, windows, **kwargs)
    assert a == compare_population(pop, windows, **kwargs)
    assert a['comparisons'][0]['effects'] == a['comparisons'][1]['effects']
    kwargs['seed'] = 41
    assert a['comparisons'][0]['effects']['rmse_benefit']['descriptive_resampling_range'] != compare_population(pop, windows, **kwargs)['comparisons'][0]['effects']['rmse_benefit']['descriptive_resampling_range']


def test_sparse_blocks_and_uncovered_horizons_withhold_ci_pvalues():
    result = compare(saved_frame(3))
    effect = result['comparisons'][0]['effects']['loss_benefit']
    assert effect['pvalue'] is None and effect['confidence_interval'] is None
    assert any('insufficient' in reason for reason in effect['unavailable_reasons'])
    frame = saved_frame()
    frame['target_observation_date'] = pd.to_datetime(frame.target_observation_date.map(lambda v: v.date() + timedelta(days=10)))
    frame['target_horizon_calendar_days'] = 11
    effect = compare(frame)['comparisons'][0]['effects']['loss_benefit']
    assert 'W:maximum_horizon_not_covered' in effect['unavailable_reasons']


def test_empty_sampled_stratum_is_never_redrawn_or_silently_dropped():
    pop, _ = prepare(saved_frame(2))
    windows = {'W': ['2020-01-01', '2022-01-01']}
    result = compare_population(pop, windows, models=('model',), lengths={'W': 28}, iterations=100, seed=1)
    assert result['undefined_replicates'] > 0
    effect = result['comparisons'][0]['effects']['loss_benefit']
    assert effect['descriptive_resampling_range'] is None
    assert effect['pvalue'] is None


def test_mape_zero_actual_does_not_zero_fill_or_remove_row():
    frame = saved_frame()
    frame.loc[0, 'target_price_t_plus_1'] = 0
    report = compare(frame)['comparisons'][0]
    assert report['n'] == 80 and report['model_rmse'] > 0
    assert report['secondary_point_metrics']['mape_pct']['model'] is None
    assert report['effects']['mape_benefit_pp']['estimate'] is None
    assert report['effects']['loss_benefit']['estimate'] is not None


def test_nonlinear_pooled_rmse_and_fixed_stratum_weights():
    frame = saved_frame(4)
    frame['closing_price_birr'] = frame.target_price_t_plus_1 + [2, 4, 4, 4]
    frame['prediction'] = frame.target_price_t_plus_1 + [1, 3, 3, 3]
    windows = {'A': ['2020-01-01', '2020-01-08'], 'B': ['2020-01-08', '2020-02-01']}
    pop = align_predictions({'model': frame}, windows, {'A': 1, 'B': -1})
    report = compare_population(pop, windows, models=('model',), lengths={'A': 7, 'B': 28}, iterations=10)['comparisons'][0]
    assert report['model_rmse'] == math.sqrt(7)
    assert report['persistence_rmse'] == math.sqrt(13)
    assert report['effects']['rmse_benefit']['estimate'] == math.sqrt(13) - math.sqrt(7)
    assert report['effects']['loss_benefit']['estimate'] == 6
    # Each stratum has one block, so the resampled pooled estimate must use
    # original 1/4 and 3/4 shares, not equal-fold weights or average fold RMSE.
    assert report['effects']['rmse_benefit']['descriptive_resampling_range'] == [math.sqrt(13) - math.sqrt(7)] * 2


def test_finite_inputs_with_overflowing_derived_losses_are_rejected():
    frame = saved_frame()
    frame['prediction'] = 1e308
    with pytest.raises(ValueError, match='overflow'):
        compare(frame)


def test_resampled_nonlinear_metric_matches_independent_explicit_row_reference():
    frame = saved_frame(4)
    frame['closing_price_birr'] = frame.target_price_t_plus_1 + [2, 3, 4, 5]
    frame['prediction'] = frame.target_price_t_plus_1 + [1, 2, 3, 4]
    pop, windows = prepare(frame)
    result = compare_population(pop, windows, models=('model',), lengths={'W': 14}, iterations=199, seed=123)
    rng = np.random.default_rng(123)
    choices = rng.integers(2, size=(199, 2))
    expected = []
    for chosen_blocks in choices:
        rows = [r for b in chosen_blocks for r in (2*b, 2*b+1)]
        base_errors = np.array([2, 3, 4, 5])[rows]
        model_errors = np.array([1, 2, 3, 4])[rows]
        expected.append(math.sqrt(np.mean(base_errors**2)) - math.sqrt(np.mean(model_errors**2)))
    effect = result['comparisons'][0]['effects']['rmse_benefit']
    assert effect['descriptive_resampling_range'] == pytest.approx(np.quantile(expected, [.025, .975]))


def test_three_class_direction_includes_ties_and_frozen_majority_denominator():
    frame = saved_frame(4)
    frame['closing_price_birr'] = 100.
    frame['target_price_t_plus_1'] = [100., 102., 102., 98.]
    frame['prediction'] = [100., 100., 102., 98.]
    report = compare(frame)['comparisons'][0]
    assert report['secondary_point_metrics']['directional_accuracy_pct'] == {'model': 75., 'persistence': 25.}
    assert report['majority_directional_accuracy_pct'] == 50.
    assert report['effects']['direction_benefit_pp']['estimate'] == 50.
    assert report['effects']['majority_direction_benefit_pp']['estimate'] == 25.


def test_zero_error_baseline_replicate_only_disables_affected_relative_range():
    frame = saved_frame(4)
    frame['closing_price_birr'] = 100.
    frame['target_price_t_plus_1'] = [100., 102., 102., 98.]
    frame['prediction'] = [100., 100., 102., 98.]
    result = compare(frame)
    report = result['comparisons'][0]
    relative = report['effects']['relative_rmse_improvement_pct']
    assert result['n'] == 4 and result['undefined_replicates'] == 0
    assert relative['estimate'] == pytest.approx(100 * (math.sqrt(3) - 1) / math.sqrt(3))
    assert relative['descriptive_resampling_range'] is None
    assert 'undefined_resampled_metric:no_redraw_or_drop' in relative['unavailable_reasons']
    assert report['effects']['loss_benefit']['estimate'] == 2
    assert report['effects']['loss_benefit']['descriptive_resampling_range'] is not None
    assert report['effects']['direction_benefit_pp']['estimate'] == 50


def test_entry_point_rejects_existing_or_outside_output_before_reading_inputs(tmp_path, monkeypatch):
    from reports.validation.M07 import run_analysis
    home = tmp_path / 'evidence'
    home.mkdir()
    monkeypatch.setattr(run_analysis, 'HOME', home)
    with pytest.raises(ValueError, match='NEW M07'):
        run_analysis.run(tmp_path / 'absent.json', tmp_path / 'outside')
    with pytest.raises(ValueError, match='NEW M07'):
        run_analysis.run(tmp_path / 'absent.json', home)
    assert list(home.iterdir()) == []


def test_entry_point_rejects_modified_protocol_before_reading_inputs(tmp_path, monkeypatch):
    from reports.validation.M07 import run_analysis
    monkeypatch.setattr(run_analysis, 'HOME', tmp_path)
    protocol = tmp_path / 'protocol.json'
    protocol.write_text('{}')
    protocol.with_suffix('.sha256').write_text('0' * 64)
    with pytest.raises(ValueError, match='fingerprint'):
        run_analysis.run(protocol, tmp_path / 'new')
    assert not (tmp_path / 'new').exists()


@pytest.mark.parametrize('value', [0, -1, 1.5, True])
def test_invalid_resampling_budget(value):
    pop, windows = prepare()
    with pytest.raises(ValueError, match='Iterations'):
        compare_population(pop, windows, models=('model',), lengths={'W': 7}, iterations=value)
