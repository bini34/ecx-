"""Paired calendar-block comparisons of already saved, identity-aligned forecasts.

No estimator, artifact deserializer, dataset writer or serving configuration is
used here. Statistical intervals concern performance differences, not prices.
See the frozen M07 protocol for interpretation and inferential availability.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd

MODELS = ('ridge', 'random_forest', 'xgboost', 'blend')
IDENTITY = ('observation_id', 'instrument_id', 'symbol', 'warehouse', 'production_year',
            'feature_observation_date', 'target_observation_date',
            'target_horizon_calendar_days', 'closing_price_birr', 'target_price_t_plus_1',
            'seen_in_training', 'source_file_sha256', 'source_sheet', 'source_count', 'source_record_ids')
EFFECTS = ('loss_benefit', 'rmse_benefit', 'relative_rmse_improvement_pct',
           'mae_benefit', 'mape_benefit_pp', 'direction_benefit_pp', 'majority_direction_benefit_pp')


def _finite(values, name):
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid numerical input: {name}') from exc
    if not np.isfinite(array).all():
        raise ValueError(f'Missing or nonfinite input: {name}')
    return array


def align_predictions(frames: Mapping[str, pd.DataFrame], windows, majority):
    """Require exact ID sets and metadata; order each component by reference ID.

    The input is an already scored population, not a request to filter failures.
    No absent/failed prediction or identity field is silently removed.
    """
    if not frames:
        raise ValueError('Empty prediction population')
    aligned = {}
    reference = None
    for name, frame in frames.items():
        required = set(IDENTITY) | {'prediction', 'evaluated', 'evaluation_exclusion_reasons'}
        if required - set(frame):
            raise ValueError(f'Missing alignment fields: {name}: {sorted(required - set(frame))}')
        if frame.empty or frame.observation_id.isna().any() or frame.observation_id.duplicated().any():
            raise ValueError(f'Empty, missing or duplicate observation IDs: {name}')
        if not frame.observation_id.map(lambda v: isinstance(v, str) and bool(v.strip())).all():
            raise ValueError('Observation IDs must be nonempty strings')
        if frame[list(IDENTITY)].isna().any().any():
            raise ValueError(f'Missing identity metadata: {name}')
        if not frame.evaluated.map(lambda v: isinstance(v, (bool, np.bool_)) and bool(v)).all():
            raise ValueError(f'Failed/unevaluated predictions: {name}')
        if not frame.evaluation_exclusion_reasons.eq('').all():
            raise ValueError(f'Unexpected evaluation exclusions: {name}')
        ordered = frame.set_index('observation_id', drop=False)
        if reference is None:
            reference = ordered
        if set(ordered.index) != set(reference.index):
            raise ValueError(f'Mismatched observation populations: {name}')
        ordered = ordered.loc[reference.index]
        for column in IDENTITY:
            if not ordered[column].equals(reference[column]):
                raise ValueError(f'Mismatched prediction metadata: {name}/{column}')
        aligned[name] = _finite(ordered.prediction, name)
        if np.any(aligned[name] <= 0):
            raise ValueError('Predicted prices must be positive')
    population = reference[list(IDENTITY)].reset_index(drop=True).copy()
    for name, values in aligned.items():
        population[name] = values
    for key in ('closing_price_birr', 'target_price_t_plus_1', 'target_horizon_calendar_days'):
        population[key] = _finite(population[key], key)
    if (population.closing_price_birr <= 0).any() or (population.target_price_t_plus_1 < 0).any():
        raise ValueError('Invalid current or target price')
    for key in ('feature_observation_date', 'target_observation_date'):
        population[key] = pd.to_datetime(population[key], errors='raise')
        dates = population[key]
        if dates.dt.tz is not None or dates.isna().any() or not dates.eq(dates.dt.normalize()).all():
            raise ValueError('Dates must be known timezone-free calendar dates')
    horizon = (population.target_observation_date - population.feature_observation_date).dt.days
    if not np.array_equal(horizon.to_numpy(), population.target_horizon_calendar_days) or (horizon <= 0).any():
        raise ValueError('Inconsistent or nonpositive target horizon')
    population['stratum'] = ''
    for name, (start, end) in windows.items():
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        if start >= end:
            raise ValueError('Invalid stratum window')
        mask = population.feature_observation_date.ge(start) & population.feature_observation_date.lt(end)
        if population.loc[mask, 'stratum'].ne('').any():
            raise ValueError('Overlapping stratum windows')
        if (population.loc[mask, 'target_observation_date'] >= end).any():
            raise ValueError('Target crosses stratum boundary')
        population.loc[mask, 'stratum'] = name
    if population.stratum.eq('').any() or set(population.stratum) != set(windows):
        raise ValueError('Population outside windows or empty stratum')
    if set(majority) != set(windows) or any(v not in (-1, 0, 1) for v in majority.values()):
        raise ValueError('Invalid frozen training-majority reference')
    population['majority_direction'] = population.stratum.map(majority)
    return population


def calendar_blocks(population, windows, lengths):
    """All rows on a feature date stay together, including common-date markets.

    Empty elapsed-time blocks and partial final blocks are explicit. An interval
    can straddle a block boundary; its presence is reported, not fabricated away.
    """
    if population.empty:
        raise ValueError('Empty population')
    layouts = []
    for name, (start, end) in windows.items():
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        length = lengths[name]
        if isinstance(length, bool) or not isinstance(length, (int, np.integer)) or length <= 0:
            raise ValueError('Block lengths must be positive calendar-day integers')
        positions = np.flatnonzero(population.stratum.eq(name).to_numpy())
        if not len(positions):
            raise ValueError('Empty stratum')
        part = population.iloc[positions]
        span = (end - start).days
        if span <= 0 or (part.feature_observation_date < start).any() or (part.target_observation_date >= end).any():
            raise ValueError('Dates outside declared fold')
        codes = ((part.feature_observation_date - start).dt.days // length).to_numpy(dtype=int)
        k = math.ceil(span / length)
        counts = np.bincount(codes, minlength=k)
        block_ends = start + pd.to_timedelta((codes + 1) * length, unit='D')
        crossing = int((part.target_observation_date.to_numpy() >= block_ends.to_numpy()).sum())
        # Connected components of closed [feature,target] intervals: a metadata
        # diagnostic, never asserted to be an independently sampled population.
        components, right = 0, None
        for a, b in part.sort_values('feature_observation_date')[['feature_observation_date', 'target_observation_date']].itertuples(index=False, name=None):
            if right is None or a > right:
                components += 1
            right = b if right is None else max(right, b)
        layouts.append(dict(stratum=name, positions=positions, codes=codes, block_count=k,
                            n=len(part), span_days=span, length_days=int(length),
                            nonempty_blocks=int(np.count_nonzero(counts)), block_row_counts=counts.tolist(),
                            maximum_horizon=int(part.target_horizon_calendar_days.max()),
                            boundary_spanning_intervals=crossing, interval_overlap_components=components))
    if sum(item['n'] for item in layouts) != len(population):
        raise ValueError('Unaccounted stratum membership')
    return layouts


def holm_adjust(pvalues):
    """Keep the entire declared family, including unavailable (null) members."""
    clean = []
    for p in pvalues:
        if p is not None and (not np.isfinite(p) or not 0 <= p <= 1):
            raise ValueError('Invalid p-value')
        clean.append(1.0 if p is None else float(p))
    order = np.argsort(clean, kind='stable')
    adjusted = [None] * len(clean)
    previous = 0.
    for rank, index in enumerate(order):
        previous = max(previous, min(1., (len(clean) - rank) * clean[index]))
        if pvalues[index] is not None:
            adjusted[index] = previous
    return adjusted


def bootstrap_summary(draws, observed, *, reasons=()):
    """Centered bootstrap tail test; never call an uncentered tail a p-value."""
    values = _finite(draws, 'bootstrap draws')
    if values.ndim != 1 or not len(values) or not np.isfinite(observed):
        raise ValueError('Empty or invalid bootstrap summary')
    bounds = np.quantile(values, [.025, .975], method='linear').tolist()
    pvalue = float((1 + np.count_nonzero(np.abs(values - observed) >= abs(observed))) / (len(values) + 1))
    return dict(descriptive_resampling_range=bounds, confidence_interval=None if reasons else bounds,
                pvalue=None if reasons else pvalue, unavailable_reasons=list(reasons))


def _loss_matrix(population, models):
    actual = _finite(population.target_price_t_plus_1, 'actual')
    current = _finite(population.closing_price_birr, 'current')
    predictions = np.column_stack([current] + [_finite(population[m], m) for m in models])
    mape_defined = bool(np.all(actual != 0))
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        error = predictions - actual[:, None]
        square = error ** 2
        absolute = abs(error)
        ape = absolute / np.where(actual == 0, 1., abs(actual))[:, None] * 100
        correct = (np.sign(predictions - current[:, None]) == np.sign(actual - current)[:, None]).astype(float) * 100
    majority = (population.majority_direction.to_numpy() == np.sign(actual - current)).astype(float) * 100
    values = np.column_stack([np.ones(len(actual)), square, absolute, ape, correct, majority])
    _finite(values, 'derived losses (including overflow)')
    return values, mape_defined


def effects_from_means(means, model_count):
    """Accept pooled per-observation losses, not fold RMSEs."""
    p = model_count + 1
    mse, mae, mape, direction = [means[..., 1 + i * p:1 + (i + 1) * p] for i in range(4)]
    root = np.sqrt(mse)
    base = root[..., :1]
    with np.errstate(divide='ignore', invalid='ignore'):
        relative = 100 * (base - root[..., 1:]) / base
    effects = np.stack([mse[..., :1] - mse[..., 1:], base - root[..., 1:], relative,
                        mae[..., :1] - mae[..., 1:], mape[..., :1] - mape[..., 1:],
                        direction[..., 1:] - direction[..., :1],
                        direction[..., 1:] - means[..., -1:]], axis=-1)
    return effects, dict(rmse=root, mae=mae, mape_pct=mape, directional_accuracy_pct=direction,
                         majority_directional_accuracy_pct=means[..., -1])


def compare_population(population, windows, *, models=MODELS, lengths, iterations=4999, seed=42,
                       minimum_blocks=20, maximum_length_fraction=.1):
    """Bounded jointly paired block bootstrap, fixed original stratum weights.

    All models use identical block draws. Row counts vary with sampled clusters;
    each stratum's empirical mean is reweighted by its original population share.
    No empty replicate is redrawn and no failed observation is discarded.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError('Iterations must be a positive integer')
    if minimum_blocks < 2 or not 0 < maximum_length_fraction <= 1:
        raise ValueError('Invalid inferential diagnostics')
    layouts = calendar_blocks(population, windows, lengths)
    values, mape_defined = _loss_matrix(population, models)
    observed_means = values.mean(axis=0)
    _finite(observed_means, 'pooled losses (including summation overflow)')
    observed, metrics = effects_from_means(observed_means, len(models))
    rng = np.random.default_rng(seed)
    means = np.zeros((iterations, values.shape[1]))
    sampled_counts = np.zeros(iterations, dtype=np.int64)
    undefined = np.zeros(iterations, dtype=bool)
    reasons = []
    for layout in layouts:
        k = layout['block_count']
        sums = np.zeros((k, values.shape[1]))
        np.add.at(sums, layout['codes'], values[layout['positions']])
        if layout['nonempty_blocks'] < minimum_blocks:
            reasons.append(layout['stratum'] + ':insufficient_nonempty_blocks')
        if layout['length_days'] / layout['span_days'] > maximum_length_fraction:
            reasons.append(layout['stratum'] + ':block_length_too_large_for_span')
        if layout['length_days'] < layout['maximum_horizon']:
            reasons.append(layout['stratum'] + ':maximum_horizon_not_covered')
        # Batch bounded independently of observation count; never create B x N
        # copies of forecasts. Each selected block carries its entire cross section.
        for begin in range(0, iterations, 128):
            stop = min(iterations, begin + 128)
            selections = rng.integers(k, size=(stop - begin, k))
            total = sums[selections].sum(axis=1)
            count = total[:, 0]
            undefined[begin:stop] |= count == 0
            sampled_counts[begin:stop] += count.astype(np.int64)
            means[begin:stop] += total / np.where(count == 0, 1., count)[:, None] * layout['n'] / len(population)
    if undefined.any():
        reasons.append('empty_stratum_in_bootstrap_replicate:no_redraw_or_drop')
    _finite(means, 'resampled losses (including summation overflow)')
    draws, _ = effects_from_means(means, len(models))
    reports = []
    p = len(models) + 1
    for index, model in enumerate(models):
        own_reasons = reasons.copy()
        differential = values[:, 1] - values[:, 2 + index]
        if np.ptp(differential) == 0 and differential[0] != 0:
            own_reasons.append('constant_nonzero_paired_loss')
        if np.ptp(differential) == 0 and differential[0] == 0:
            # Distinct forecasts can have identical squared loss; no estimated
            # stochastic variance. The observed identity alone is not equivalence.
            own_reasons.append('constant_zero_paired_loss:observed_no_edge_only')
        effects = {}
        for j, effect in enumerate(EFFECTS):
            point = float(observed[index, j])
            extra = []
            if effect == 'mape_benefit_pp' and not mape_defined:
                extra.append('actual_zero:MAPE_undefined_for_entire_population')
            if not np.isfinite(point):
                extra.append('undefined_metric_or_zero_baseline_error')
            if not np.isfinite(draws[:, index, j]).all():
                extra.append('undefined_resampled_metric:no_redraw_or_drop')
            if undefined.any() or extra:
                summary = dict(descriptive_resampling_range=None, confidence_interval=None, pvalue=None,
                               unavailable_reasons=own_reasons + extra)
            else:
                summary = bootstrap_summary(draws[:, index, j], point, reasons=own_reasons)
                if effect != 'loss_benefit':
                    summary['pvalue'] = None  # Secondary outcomes have no declared hypothesis tests.
            point_defined = np.isfinite(point) and (effect != 'mape_benefit_pp' or mape_defined)
            effects[effect] = dict(estimate=point if point_defined else None, **summary)
        metric = lambda key, i: float(metrics[key][i])
        reports.append(dict(model=model, n=len(population), persistence_rmse=metric('rmse', 0),
            model_rmse=metric('rmse', index + 1), effects=effects,
            secondary_point_metrics={key: {'model': metric(key, index + 1) if key != 'mape_pct' or mape_defined else None,
                'persistence': metric(key, 0) if key != 'mape_pct' or mape_defined else None}
                for key in ['mae', 'mape_pct', 'directional_accuracy_pct']},
            majority_directional_accuracy_pct=float(metrics['majority_directional_accuracy_pct'])))
    adjusted = holm_adjust([r['effects']['loss_benefit']['pvalue'] for r in reports])
    for report, value in zip(reports, adjusted):
        report['adjusted_pvalue'] = value
        if value is None:
            report['conclusion'] = 'Inference unavailable; observed effects do not establish superiority or equivalence'
        elif value <= .05:
            report['conclusion'] = 'Conditional evidence of ' + ('benefit' if report['effects']['loss_benefit']['estimate'] > 0 else 'harm')
        else:
            report['conclusion'] = 'No rejection after Holm correction; not evidence of equivalence'
    return dict(n=len(population), iterations=iterations, nominal_blocks=sum(x['block_count'] for x in layouts),
        effective_independent_replications=None,
        blocks=[{key: value for key, value in layout.items() if key not in ('positions', 'codes')} for layout in layouts],
        sampled_row_count_range=[int(sampled_counts.min()), int(sampled_counts.max())],
        undefined_replicates=int(undefined.sum()), comparison_family_size=len(models), comparisons=reports)
