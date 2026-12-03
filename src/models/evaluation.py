"""M03 identity-aligned price metrics and fit-free persistence.

Price units follow the supplied code-defined ETB/feresula proxy. No model
training, source-price filling, horizon cap, or test-driven selection here.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DIRECTION_NAMES = {-1: 'down', 0: 'unchanged', 1: 'up'}


def _vector(values, name):
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or not np.isfinite(result).all():
        raise ValueError(f'{name} must be a finite one-dimensional vector; missing/nonfinite values cannot be silently dropped')
    return result


def movement_directions(prices, current):
    prices, current = _vector(prices,'prices'), _vector(current,'current prices')
    if len(prices) != len(current):
        raise ValueError('Direction vectors must have equal lengths')
    with np.errstate(over='ignore', invalid='ignore'):
        changes = prices-current
    if not np.isfinite(changes).all():
        raise ValueError('Direction arithmetic overflow')
    return np.sign(changes).astype(int)


def _frequencies(directions):
    n = len(directions)
    return {name: dict(count=int(np.sum(directions == code)),
                      percent=float(100*np.mean(directions == code)) if n else None)
            for code,name in DIRECTION_NAMES.items()}


def price_metrics(actual, predicted, current=None):
    """Strict finite vectors; undefined metrics are None with explicit reasons.

    All nonempty errors share N. Any zero actual makes full-population MAPE
    undefined (no epsilon/subset substitution). R-squared needs >=2 nonconstant actuals.
    Three-class direction includes ties; binary accuracy excludes only actual
    ties, counts unchanged predictions as errors, and reports its denominator.
    """
    y,p = _vector(actual,'actual'),_vector(predicted,'predicted')
    if len(y) != len(p):
        raise ValueError('Actual and predicted lengths differ')
    base = None if current is None else _vector(current,'current')
    if base is not None and len(base) != len(y):
        raise ValueError('Current and target lengths differ')
    n = len(y)
    result = dict(n=n, price_unit='ETB/feresula (code-defined reported-close proxy)',
        mae=None,rmse=None,mape_pct=None,r2=None, max_absolute_error=None,
        directional_accuracy_pct=None,directional_n=0,
        binary_directional_accuracy_pct=None,binary_directional_n=0,
        actual_direction_frequencies=None,predicted_direction_frequencies=None,
        always_up_directional_reference_pct=None, mape_zero_actual_count=int(np.sum(y == 0)),
        mape_nonzero_actual_count=int(np.sum(y != 0)), undefined_reasons={})
    reasons=result['undefined_reasons']
    if n == 0:
        reasons.update({key:'empty_evaluation' for key in ['mae','rmse','mape_pct','r2','directional_accuracy_pct','binary_directional_accuracy_pct']})
        return result
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        errors = y-p
        squared = errors*errors
        if not np.isfinite(errors).all() or not np.isfinite(squared).all():
            raise ValueError('Metric arithmetic overflow; no finite error metric can be reported at this scale')
        result['mae']=float(mean_absolute_error(y,p))
        result['rmse']=float(np.sqrt(mean_squared_error(y,p)))
        result['max_absolute_error']=float(np.max(np.abs(errors)))
        if np.any(y == 0):
            reasons['mape_pct']='zero_actual_denominator_in_population'
        else:
            value=float(100*np.mean(np.abs(errors)/np.abs(y)))
            if np.isfinite(value):
                result['mape_pct']=value
            else:
                reasons['mape_pct']='nonfinite_metric_arithmetic'
        if n < 2:
            reasons['r2']='requires_at_least_two_observations'
        elif np.all(y == y[0]):
            reasons['r2']='constant_actual_targets'
        else:
            value=float(r2_score(y,p,force_finite=False))
            if np.isfinite(value):
                result['r2']=value
            else:
                reasons['r2']='nonfinite_metric_arithmetic'
    if not np.isfinite(result['mae']) or not np.isfinite(result['rmse']):
        raise ValueError('Nonfinite aggregate error metric')
    if base is None:
        reasons['directional_accuracy_pct']='current_prices_not_supplied'
        reasons['binary_directional_accuracy_pct']='current_prices_not_supplied'
        return result
    actual_dir,pred_dir=movement_directions(y,base),movement_directions(p,base)
    result['directional_n']=n
    result['directional_accuracy_pct']=float(100*np.mean(actual_dir == pred_dir))
    result['actual_direction_frequencies']=_frequencies(actual_dir)
    result['predicted_direction_frequencies']=_frequencies(pred_dir)
    result['always_up_directional_reference_pct']=float(100*np.mean(actual_dir == 1))
    nonflat=actual_dir != 0
    result['binary_directional_n']=int(np.sum(nonflat))
    if nonflat.any():
        result['binary_directional_accuracy_pct']=float(100*np.mean(actual_dir[nonflat] == pred_dir[nonflat]))
    else:
        reasons['binary_directional_accuracy_pct']='no_nonflat_actual_movements'
    return result


def calculate_metrics(y_true,y_pred,y_base=None):
    """Legacy array-call compatibility; canonical evaluation aligns IDs first."""
    m=price_metrics(y_true,y_pred,y_base)
    return {'RMSE':m['rmse'],'MAE':m['mae'],'MAPE (%)':m['mape_pct'],'R2 Score':m['r2'],
            'Directional Accuracy (%)':m['directional_accuracy_pct'],'Evaluated Observations':m['n'],
            'metric_details':m}


def _identities(frame):
    required={'observation_id','instrument_id','trade_date'}
    if not required.issubset(frame):
        raise ValueError(f'Missing observation metadata: {sorted(required-set(frame))}')
    if frame[['observation_id','instrument_id']].isna().any().any() or any(
            frame[c].astype(str).str.strip().eq('').any() for c in ['observation_id','instrument_id']):
        raise ValueError('Missing observation/instrument identity')
    if frame.observation_id.duplicated().any():
        raise ValueError('Duplicate observation identities')
    dates=pd.to_datetime(frame.trade_date,errors='raise')
    if dates.isna().any() or dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all():
        raise ValueError('Date-only observation metadata required')
    if 'feature_observation_date' in frame and not dates.eq(pd.to_datetime(frame.feature_observation_date)).all():
        raise ValueError('Feature date disagrees with trade date')
    return dates


def persistence_predictions(observations):
    """Only current known price and current identities/dates are read.

    A final row may have a legitimate current-price forecast, but no fabricated
    future actual/target. Unavailable or invalid current prices have NO forecast.
    """
    dates=_identities(observations)
    if 'closing_price_birr' not in observations:
        raise ValueError('Current closing price required')
    current=pd.to_numeric(observations.closing_price_birr,errors='coerce')
    known=current.notna() & np.isfinite(current) & current.gt(0)
    missing=observations.closing_price_birr.isna()
    return pd.DataFrame(dict(observation_id=observations.observation_id,
        instrument_id=observations.instrument_id,feature_observation_date=dates,
        prediction=current.where(known),prediction_available=known,
        prediction_status=np.select([known,missing],['available','missing_current_price'],default='invalid_current_price'))).reset_index(drop=True)


def evaluate_predictions(observations,predictions,*,eligibility_column='feature_target_eligible',training_instruments=None):
    """Exact ID-set alignment; invalid eligible predictions raise, never shrink N.

    Return an audit for ALL supplied observations, and metrics only for the
    approved population. Callers can use fold-window rows and an explicit
    evaluation_eligible mask to retain missingness and endpoint exclusions.
    """
    dates=_identities(observations)
    required={'target_observation_date','closing_price_birr','target_price_t_plus_1',eligibility_column}
    if not required.issubset(observations):
        raise ValueError(f'Missing evaluation fields: {sorted(required-set(observations))}')
    if not pd.api.types.is_bool_dtype(observations[eligibility_column]) or observations[eligibility_column].isna().any():
        raise ValueError('Evaluation eligibility must be explicit non-null booleans')
    fields={'observation_id','instrument_id','feature_observation_date','prediction'}
    if not fields.issubset(predictions) or predictions.observation_id.duplicated().any():
        raise ValueError('Missing prediction fields or duplicate prediction IDs')
    if set(observations.observation_id) != set(predictions.observation_id):
        raise ValueError('Prediction and observation identity sets differ; no implicit inner join or positional alignment')
    d=observations.copy().reset_index(drop=True)
    pred=predictions.set_index('observation_id').loc[d.observation_id]
    if (pred.instrument_id.tolist()!=d.instrument_id.tolist()
            or pd.to_datetime(pred.feature_observation_date).tolist()!=dates.tolist()):
        raise ValueError('Prediction instrument/date metadata disagrees with observation identity')
    d['feature_observation_date']=pd.to_datetime(d.trade_date)
    d['target_observation_date']=pd.to_datetime(d.target_observation_date)
    d['prediction']=pd.to_numeric(pred.prediction,errors='coerce').to_numpy()
    reasons=[]
    for r in d.to_dict('records'):
        prior=r.get('population_exclusion_reason','')
        row=set(filter(None,('' if pd.isna(prior) else str(prior)).split(';')))
        if not r[eligibility_column]:
            row.add('outside_approved_evaluation_population')
        for column in ['closing_price_birr','target_price_t_plus_1','prediction']:
            value=r[column]
            if pd.isna(value):
                row.add('missing_'+column)
            elif not np.isfinite(value):
                row.add('nonfinite_'+column)
            elif column!='prediction' and value<=0:
                row.add('nonpositive_'+column)
        if pd.isna(r['target_observation_date']) or r['target_observation_date']<=r['feature_observation_date']:
            row.add('unavailable_or_nonforward_target_date')
        if r[eligibility_column] and row:
            raise ValueError('An eligible observation has invalid outcomes/predictions or exclusion reasons; refusing to change the evaluation population')
        reasons.append(';'.join(sorted(row)))
    d['evaluation_exclusion_reasons']=pd.Series(reasons,index=d.index,dtype=str)
    d['evaluated']=d.evaluation_exclusion_reasons.eq('')
    d['seen_in_training']=(d.instrument_id.isin(training_instruments) if training_instruments is not None else None)
    d['actual_direction']=np.nan;d['predicted_direction']=np.nan
    ok=d.evaluated
    d.loc[ok,'actual_direction']=movement_directions(d.loc[ok,'target_price_t_plus_1'],d.loc[ok,'closing_price_birr'])
    d.loc[ok,'predicted_direction']=movement_directions(d.loc[ok,'prediction'],d.loc[ok,'closing_price_birr'])
    d=d.sort_values(['feature_observation_date','instrument_id','observation_id']).reset_index(drop=True)
    return d,summarize_evaluation(d)


def summarize_evaluation(audit):
    if audit.observation_id.duplicated().any():
        raise ValueError('Repeated observation identities cannot be pooled/deduplicated silently')
    d=audit.sort_values(['feature_observation_date','instrument_id','observation_id'])
    ok=d[d.evaluated]
    result=price_metrics(ok.target_price_t_plus_1,ok.prediction,ok.closing_price_birr)
    result.update(input_observations=len(d),excluded_observations=int((~d.evaluated).sum()),
        exclusion_counts_nonexclusive=d.evaluation_exclusion_reasons.str.split(';').explode().loc[lambda s:s.ne('')].value_counts().to_dict(),
        evaluated_instruments=ok.instrument_id.nunique())
    if 'target_horizon_calendar_days' in ok:
        h=ok.target_horizon_calendar_days.astype(float)
        result['forecast_horizon_days']=dict(minimum=float(h.min()) if len(h) else None,
            median=float(h.median()) if len(h) else None,maximum=float(h.max()) if len(h) else None,
            one_day_percent=float(100*h.eq(1).mean()) if len(h) else None)
    if ok.seen_in_training.notna().all():
        result['seen_training_observations']=int(ok.seen_in_training.eq(True).sum())
        result['unseen_training_observations']=int(ok.seen_in_training.eq(False).sum())
        result['unseen_training_instruments']=ok.loc[ok.seen_in_training.eq(False),'instrument_id'].nunique()
    return result
