"""M04 retrospective diagnostic reports; no fitting, feature selection or weights."""
import numpy as np
import pandas as pd

from src.models.evaluation import movement_directions, price_metrics
from src.models.feature_diagnostics import _check_training_dates, category_coverage

HORIZON_GROUPS=('1 day','2-3 days','4-7 days','8-30 days','31-90 days','>90 days')


def horizon_groups(values):
    x=pd.to_numeric(values,errors='raise').astype(float)
    known=x.notna()
    if (known&(~np.isfinite(x)|x.le(0)|x.mod(1).ne(0))).any():
        raise ValueError('Known horizon must be positive finite integer calendar days')
    return pd.cut(x,[0,1,3,7,30,90,np.inf],labels=HORIZON_GROUPS).astype(object).where(known,'unavailable')


def distribution(values):
    x=np.asarray(values,dtype=float)
    if x.ndim!=1 or not np.isfinite(x).all():raise ValueError('Finite diagnostic values required')
    return dict(n=len(x),mean=float(np.mean(x)) if len(x) else None,
        sample_std=float(np.std(x,ddof=1)) if len(x)>1 else None,
        **{name:float(np.quantile(x,q)) if len(x) else None for q,name in
           [(0,'minimum'),(.05,'p05'),(.25,'p25'),(.5,'median'),(.75,'p75'),(.95,'p95'),(1,'maximum')]})


def baseline_relative_metrics(model,baseline):
    if model.observation_id.duplicated().any() or baseline.observation_id.duplicated().any():
        raise ValueError('Duplicate comparison identities')
    if set(model.observation_id)!=set(baseline.observation_id):raise ValueError('Identical comparison populations required')
    a=model.sort_values('observation_id').reset_index(drop=True)
    b=baseline.set_index('observation_id').loc[a.observation_id].reset_index()
    for c in ['instrument_id','feature_observation_date','target_observation_date',
              'closing_price_birr','target_price_t_plus_1','evaluated']:
        if not a[c].equals(b[c]):raise ValueError('Comparison identities, actuals or evaluation masks differ')
    a=a[a.evaluated];b=b[b.evaluated]
    m=price_metrics(a.target_price_t_plus_1,a.prediction,a.closing_price_birr)
    ref=price_metrics(b.target_price_t_plus_1,b.prediction,b.closing_price_birr)
    reasons={};result={'n':m['n']}
    for key in ['mae','rmse','mape_pct']:
        base,value=ref[key],m[key]
        if base is None or value is None or base==0:
            result[key+'_improvement_pct']=None
            reasons[key]='undefined_metric_or_zero_baseline_error'
        else:result[key+'_improvement_pct']=float(100*(base-value)/base)
    result['direction_improvement_percentage_points']=(m['directional_accuracy_pct']-ref['directional_accuracy_pct'] if m['n'] else None)
    result['undefined_reasons']=reasons
    return result


def training_majority_direction(training,cutoff):
    boundary=pd.Timestamp(cutoff)
    if pd.isna(boundary) or boundary>pd.Timestamp('2025-01-01'):
        raise ValueError('Training majority cannot use heldout labels')
    _check_training_dates(training,boundary)
    if training.empty:raise ValueError('No training labels for majority benchmark')
    directions=movement_directions(training.target_price_t_plus_1,training.closing_price_birr)
    counts={str(code):int(np.sum(directions==code)) for code in (-1,0,1)}
    chosen=max((-1,0,1),key=lambda code:counts[str(code)])
    return dict(predicted_class=chosen,training_n=len(directions),training_class_counts=counts,
        tie_policy='Choose first maximum in fixed down(-1), unchanged(0), up(1) order',
        kind='Directional classification reference only; no numerical price forecast')


def majority_validation_score(reference,audit):
    d=audit[audit.evaluated]
    actual=movement_directions(d.target_price_t_plus_1,d.closing_price_birr)
    code=reference['predicted_class']
    if code not in (-1,0,1):raise ValueError('Invalid direction class')
    return dict(n=len(d),predicted_class=code,
        accuracy_pct=float(100*np.mean(actual==code)) if len(d) else None,
        kind='Training-label majority direction, not a price-error benchmark')


def _group_summary(d,dimension,label):
    m=price_metrics(d.target_price_t_plus_1,d.prediction,d.closing_price_birr)
    return dict(dimension=dimension,group=str(label),observation_count=len(d),
        instrument_count=int(d.instrument_id.nunique()),small_subgroup=len(d)<30,
        metrics=m,actual_price_change=distribution(d.target_price_t_plus_1-d.closing_price_birr),
        actual_return_pct=distribution(100*(d.target_price_t_plus_1/d.closing_price_birr-1)),
        residual=distribution(d.prediction-d.target_price_t_plus_1),
        absolute_error=distribution(abs(d.prediction-d.target_price_t_plus_1)))


def diagnostic_report(audit, *, price_edges=(), worst_n=20):
    """Consume an identity-aligned audit from evaluate_predictions, never raw arrays.

    Realized horizon/direction and residual strata are RETROSPECTIVE metadata.
    Price edges must come from fold training only; [] gives one unbounded bin.
    Empty/small groups remain visible with undefined-score reasons. No cap/drop.
    """
    if audit.observation_id.duplicated().any():raise ValueError('Duplicate diagnostic observation IDs')
    if worst_n<0:raise ValueError('Nonnegative worst-error count required')
    edges=np.asarray(price_edges,dtype=float)
    if edges.ndim!=1 or not np.isfinite(edges).all() or (np.diff(edges)<=0).any():
        raise ValueError('Finite strictly increasing training-price edges required')
    d=audit.loc[audit.evaluated,['observation_id','instrument_id','feature_observation_date',
        'target_observation_date','closing_price_birr','target_price_t_plus_1','prediction',
        'target_horizon_calendar_days','seen_in_training']].copy()
    d=d.sort_values(['feature_observation_date','instrument_id','observation_id']).reset_index(drop=True)
    # Validate every scored number before any grouping; missing/nonfinite cannot disappear.
    price_metrics(d.target_price_t_plus_1,d.prediction,d.closing_price_birr)
    if d.target_horizon_calendar_days.isna().any() or d.seen_in_training.isna().any():
        raise ValueError('Scored diagnostic rows require known horizon and fold training membership')
    d['horizon_group']=horizon_groups(d.target_horizon_calendar_days)
    d['actual_direction']=movement_directions(d.target_price_t_plus_1,d.closing_price_birr)
    d['price_bin']=pd.cut(d.closing_price_birr,[-np.inf,*edges,np.inf],labels=False).astype(int)+1
    rows=[_group_summary(d,'overall','all')]
    for label in HORIZON_GROUPS:rows.append(_group_summary(d[d.horizon_group.eq(label)],'horizon',label))
    for label,code in [('seen',True),('unseen',False)]:
        rows.append(_group_summary(d[d.seen_in_training.eq(code)],'instrument_status',label))
    for label in sorted(d.instrument_id.unique()):rows.append(_group_summary(d[d.instrument_id.eq(label)],'instrument',label))
    for label in range(1,len(edges)+2):rows.append(_group_summary(d[d.price_bin.eq(label)],'training_price_bin',label))
    for label,code in [('down',-1),('unchanged',0),('up',1)]:
        rows.append(_group_summary(d[d.actual_direction.eq(code)],'actual_direction',label))
    worst=d.assign(residual=d.prediction-d.target_price_t_plus_1,
        absolute_error=abs(d.prediction-d.target_price_t_plus_1)).sort_values(
            ['absolute_error','observation_id'],ascending=[False,True]).head(worst_n)
    records=[]
    for r in worst.to_dict('records'):
        for c in ['feature_observation_date','target_observation_date']:r[c]=str(pd.Timestamp(r[c]).date())
        records.append(r)
    return dict(n=len(d),input_n=len(audit),excluded_n=len(audit)-len(d),
        residual_definition='prediction - actual; positive means overprediction',
        small_subgroup_threshold=30,small_subgroup_policy='Descriptive only, no uncertainty/significance guarantee; retain all groups',
        training_price_edges=list(edges),groups=rows,worst_errors=records)


def fold_diagnostics(training,audit, *, fold_id,cutoff,endpoint):
    a,b=pd.Timestamp(cutoff),pd.Timestamp(endpoint)
    if pd.isna(a) or pd.isna(b) or a>b or b>=pd.Timestamp('2025-01-01'):
        raise ValueError('M04 uses development validation only; heldout evaluation remains M06')
    _check_training_dates(training,a)
    if not pd.to_datetime(audit.feature_observation_date).between(a,b).all():
        raise ValueError('Validation features outside declared fold')
    scored=audit[audit.evaluated]
    if not pd.to_datetime(scored.target_observation_date).le(b).all():raise ValueError('Validation target crosses endpoint')
    if set(training.observation_id)&set(audit.observation_id):raise ValueError('Training/validation identity overlap')
    expected=audit.instrument_id.isin(set(training.instrument_id))
    if not expected.equals(audit.seen_in_training):raise ValueError('Seen/unseen must use corresponding fold training membership')
    current=training.closing_price_birr.to_numpy(dtype=float)
    if not len(current) or not np.isfinite(current).all():raise ValueError('Finite training prices required')
    edges=np.unique(np.quantile(current,[.25,.5,.75])).tolist()
    result=diagnostic_report(audit,price_edges=edges)
    result.update(fold_id=fold_id,cutoff=cutoff,endpoint=endpoint,
        price_bin_policy='Current-price quartile edges from this fold training only; repeated edges collapsed',
        majority_reference=training_majority_direction(training,cutoff),
        category_coverage=category_coverage(training,scored))
    result['training_persistence_metrics']=price_metrics(training.target_price_t_plus_1,
        training.closing_price_birr,training.closing_price_birr)
    result['training_target_distributions_by_year']={}
    for year,part in training.groupby(pd.to_datetime(training.feature_observation_date).dt.year,sort=True):
        result['training_target_distributions_by_year'][str(year)]=dict(
            target_price=distribution(part.target_price_t_plus_1),
            target_ratio=distribution(part.target_price_t_plus_1/part.closing_price_birr),
            price_change=distribution(part.target_price_t_plus_1-part.closing_price_birr))
    result['majority_validation']=majority_validation_score(result['majority_reference'],audit)
    result['category_coverage_by_status']={label:category_coverage(training,scored[scored.seen_in_training.eq(flag)])
        for label,flag in [('seen',True),('unseen',False)]}
    return result


def fitted_feature_effects(pipeline,kind):
    """Inspect an already fitted compatible pipeline, never fit/predict in this function."""
    processor=pipeline.named_steps['preprocess'];model=pipeline.named_steps['model']
    names=processor.get_feature_names_out().tolist()
    if kind=='ridge':
        if not hasattr(model,'coef_'):raise ValueError('Fitted Ridge coefficients unavailable')
        values=np.asarray(model.coef_,dtype=float)
        if values.ndim!=1 or len(values)!=len(names) or not np.isfinite(values).all():raise ValueError('Invalid coefficient/name alignment')
        entries=[dict(encoded_feature=n,coefficient_on_transformed_input=float(v),coefficient_original_unit=float(v)) for n,v in zip(names,values)]
        intercept=float(model.intercept_)
        if 'numeric' in processor.named_transformers_:
            scaler=processor.named_transformers_['numeric']
            indices=processor.output_indices_['numeric']
            for i,j in enumerate(range(indices.start,indices.stop)):
                entries[j]['coefficient_original_unit']=float(values[j]/scaler.scale_[i])
                intercept-=float(values[j]*scaler.mean_[i]/scaler.scale_[i])
        return dict(kind=kind,features=entries,intercept_original_units=intercept,
            limitation='Numeric coefficients adjusted for StandardScaler; one-hot coefficients retain coding dependence. Correlation/scale/coding preclude causal or universal importance claims.')
    if kind not in ('random_forest','xgboost') or not hasattr(model,'feature_importances_'):
        raise ValueError('Supported fitted tree importance unavailable')
    values=np.asarray(model.feature_importances_,dtype=float)
    if len(values)!=len(names) or not np.isfinite(values).all():raise ValueError('Invalid importance/name alignment')
    return dict(kind=kind,features=[dict(encoded_feature=n,importance=float(v)) for n,v in zip(names,values)],
        limitation='Training impurity/gain importance can favor high-cardinality variables and split credit across correlated inputs; not causal, not heldout permutation importance.')
