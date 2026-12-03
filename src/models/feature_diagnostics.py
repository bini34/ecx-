"""M04 feature contracts and unfitted ablation factories; no experiment execution."""
from functools import partial
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.feature_engineering import PRICE_LAGS, PRICE_WINDOWS, MARKET_FEATURES
from src.target_preparation import MODEL_INPUT_COLUMNS, CATEGORICAL_INPUTS
from src.models.temporal_validation import make_model_pipeline, model_inputs

FEATURE_GROUPS = {
    'current_price': ('closing_price_birr','price_birr_per_kg'),
    'price_lags': tuple(f'price_lag_{n}' for n in PRICE_LAGS),
    'rolling_statistics': tuple(f'price_rolling_{s}_{n}' for n in PRICE_WINDOWS for s in ('mean','std','min','max')),
    'historical_returns': ('return_1d','return_5d','momentum_10d','rsi_14'),
    'volume': ('volume_ton','vol_lag_1','vol_rolling_mean_7','vol_ratio_7d'),
    'market': tuple(MARKET_FEATURES),
    'calendar': ('year','month','day','day_of_week','quarter','is_harvest_season'),
    'instrument_attributes': ('production_year','is_byproduct')+CATEGORICAL_INPUTS,
    'observation_spacing': ('days_since_last_trade',),
}
assert sorted(c for g in FEATURE_GROUPS.values() for c in g)==sorted(MODEL_INPUT_COLUMNS)


def validate_columns(columns):
    if not isinstance(columns,(tuple,list)) or not columns or len(set(columns))!=len(columns):
        raise ValueError('Nonempty ordered list/tuple of unique approved features required')
    if set(columns)-set(MODEL_INPUT_COLUMNS):
        raise ValueError('Unknown/future metadata cannot be an ablation input')
    return tuple(c for c in MODEL_INPUT_COLUMNS if c in columns)


def ablation_configurations():
    """Drop explicit predictors only; retained derived indicators are not recomputed."""
    drop_lags=set(FEATURE_GROUPS['price_lags'])|{'vol_lag_1'}
    drop_rolling=set(FEATURE_GROUPS['rolling_statistics'])|{'vol_rolling_mean_7','market_vwap_ma7','market_vwap_ma30'}
    drop_volume=set(FEATURE_GROUPS['volume'])|(set(MARKET_FEATURES)-{'market_active_symbols','market_active_instruments'})
    policies=[('A00','full',set()),('A01','current_price_only',set(MODEL_INPUT_COLUMNS)-{'closing_price_birr'}),
        ('A02','without_explicit_lags',drop_lags),('A03','without_explicit_rolling_statistics',drop_rolling),
        ('A04','without_market',set(MARKET_FEATURES)),('A05','without_volume_predictors',drop_volume),
        ('A06','without_categorical',set(CATEGORICAL_INPUTS))]
    output=[]
    for key,name,drop in policies:
        cols=validate_columns([c for c in MODEL_INPUT_COLUMNS if c not in drop])
        output.append(dict(configuration_id=key,name=name,features=list(cols),feature_count=len(cols),
            feature_sha256=hashlib.sha256(json.dumps(cols,separators=(',',':')).encode()).hexdigest()))
    assert len({tuple(c['features']) for c in output})==len(output)
    return output


def select_ablation_inputs(frame, *, columns):
    # Require the ORIGINAL full-input eligibility contract even for a smaller
    # configuration: no extra rows admitted because a troublesome feature drops.
    return model_inputs(frame).loc[:,list(validate_columns(columns))]


def _names_out(transformer, input_features, *, columns):
    return np.array(columns,dtype=object)


def make_ablation_pipeline(kind, columns, parameters=None):
    columns=validate_columns(columns)
    numeric=[c for c in columns if c not in CATEGORICAL_INPUTS]
    categorical=[c for c in columns if c in CATEGORICAL_INPUTS]
    transforms=[]
    if numeric:
        transforms.append(('numeric',StandardScaler() if kind=='ridge' else 'passthrough',numeric))
    if categorical:
        transforms.append(('categories',OneHotEncoder(handle_unknown='ignore',sparse_output=False),categorical))
    # Reuse M02 estimator/seed/job/target semantics; each call creates fresh state.
    estimator=make_model_pipeline(kind,parameters).named_steps['model']
    return Pipeline([
        ('inputs',FunctionTransformer(partial(select_ablation_inputs,columns=columns),
            feature_names_out=partial(_names_out,columns=columns))),
        ('preprocess',ColumnTransformer(transforms,remainder='drop',sparse_threshold=0)),
        ('model',estimator)])


def ablation_fold_population(fold, columns):
    """No fitting/filtering: return common IDs and selected matrices for one fold."""
    columns=validate_columns(columns)
    train,validation=fold.train,fold.validation
    return dict(train_ids=train.observation_id.tolist(),validation_ids=validation.observation_id.tolist(),
        train_inputs=select_ablation_inputs(train,columns=columns),
        validation_inputs=select_ablation_inputs(validation,columns=columns))


def _check_training_dates(frame, boundary):
    f,t=(pd.to_datetime(frame[c]) for c in ['feature_observation_date','target_observation_date'])
    if f.isna().any() or t.isna().any() or not (f.lt(boundary)&t.lt(boundary)&t.gt(f)).all():
        raise ValueError('Only purged training rows may influence feature diagnostics or learned references')


def training_feature_diagnostics(frame, cutoff, *, near_constant_fraction=.99, sparse_level_count=5):
    boundary=pd.Timestamp(cutoff)
    if pd.isna(boundary) or boundary>pd.Timestamp('2025-01-01'):
        raise ValueError('Heldout features cannot influence selection diagnostics')
    _check_training_dates(frame,boundary)
    if not 0<near_constant_fraction<=1 or sparse_level_count<1:
        raise ValueError('Invalid documented diagnostic thresholds')
    if set(MODEL_INPUT_COLUMNS)-set(frame):
        raise ValueError('Complete approved allowlist required')
    if 'observation_id' in frame:
        if frame.observation_id.duplicated().any():raise ValueError('Duplicate training identities')
        frame=frame.sort_values('observation_id')
    summary=[];levels=[]
    for c in MODEL_INPUT_COLUMNS:
        s=frame[c];known=s.dropna();counts=known.value_counts()
        modal=float(counts.iloc[0]/len(known)) if len(known) else None
        item=dict(feature=c,dtype=str(s.dtype),n=len(s),missing=int(s.isna().sum()),
            missing_fraction=float(s.isna().mean()) if len(s) else None,unique=int(known.nunique()),
            modal_fraction=modal,constant=bool(len(known) and known.nunique()==1),
            near_constant=bool(modal is not None and modal>=near_constant_fraction))
        if c in CATEGORICAL_INPUTS:
            for value,count in counts.sort_index().items():
                levels.append(dict(feature=c,level=str(value),count=int(count),sparse=bool(count<sparse_level_count)))
        else:
            x=pd.to_numeric(s,errors='raise').astype(float)
            finite=x[np.isfinite(x)]
            item['nonfinite_nonmissing']=int((x.notna()&~np.isfinite(x)).sum())
            for q,label in [(0,'minimum'),(.01,'p01'),(.25,'p25'),(.5,'median'),(.75,'p75'),(.99,'p99'),(1,'maximum')]:
                item[label]=float(finite.quantile(q)) if len(finite) else None
            if len(finite):
                lo,hi=finite.quantile([.25,.75]);iqr=hi-lo
                item['outside_3iqr_count']=int(((finite<lo-3*iqr)|(finite>hi+3*iqr)).sum())
            else:item['outside_3iqr_count']=0
        summary.append(item)
    numeric=[c for c in MODEL_INPUT_COLUMNS if c not in CATEGORICAL_INPUTS]
    values=frame[numeric].astype(float).replace([np.inf,-np.inf],np.nan)
    corr=values.corr(min_periods=2)
    correlations=[]
    for i,c in enumerate(numeric):
        for other in numeric[i+1:]:
            n=int(values[[c,other]].notna().all(axis=1).sum())
            r=corr.loc[c,other]
            correlations.append(dict(feature=c,other=other,paired_n=n,
                pearson_r=float(r) if pd.notna(r) else None,
                high_absolute_correlation=bool(pd.notna(r) and abs(r)>=.95)))
    return dict(n=len(frame),cutoff=str(boundary.date()),near_constant_fraction=near_constant_fraction,
        sparse_level_count=sparse_level_count,feature_summary=summary,category_levels=levels,
        correlations=correlations,policy='training-only, descriptive; no automatic feature removal')


def category_coverage(training, validation):
    result=[]
    for c in CATEGORICAL_INPUTS:
        train_levels=set(training[c].dropna())
        for level,count in validation[c].dropna().value_counts().sort_index().items():
            result.append(dict(feature=c,level=str(level),validation_count=int(count),
                training_count=int(training[c].eq(level).sum()),seen_in_training=bool(level in train_levels)))
        result.append(dict(feature=c,level=None,validation_count=int(validation[c].isna().sum()),
            training_count=int(training[c].isna().sum()),seen_in_training=False))
    return result


def feature_inventory(development):
    """Code-defined formulas; missing counts describe PRE-2025 feature observations."""
    if not pd.to_datetime(development.feature_observation_date).lt('2025-01-01').all():
        raise ValueError('Inventory frequencies exclude heldout observations')
    formulas={
        'closing_price_birr':'Current daily cohort reported-close proxy; all-price-known volume-weighted aggregation',
        'price_birr_per_kg':'closing_price_birr / 17', 'volume_ton':'Sum source contribution tons in current daily cohort',
        'production_year':'Source production-year cohort label; no calendar conversion',
        'year':'Current observation Gregorian year','month':'Current observation month 1..12',
        'day':'Current observation day of month','day_of_week':'Current weekday Monday=0',
        'quarter':'Current Gregorian quarter 1..4','is_harvest_season':'Current month in {10,11,12,1,2}; code-defined season proxy',
        'is_byproduct':'Case-insensitive by-product token parsed from source description',
        'days_since_last_trade':'Current date minus previous same-instrument date, calendar days',
        'return_1d':'P[t-1]/P[t-2]-1; one observation interval, not guaranteed one day',
        'return_5d':'P[t-1]/P[t-6]-1; five observation intervals',
        'momentum_10d':'P[t-1]/P[t-10]-1; nine observation intervals (legacy name)',
        'rsi_14':'14 simple gain/loss differences on shifted past prices; flat=50, gains-only=100, losses-only=0',
        'vol_lag_1':'Previous same-instrument volume',
        'vol_rolling_mean_7':'Mean of previous seven same-instrument volumes, full window',
        'vol_ratio_7d':'vol_lag_1 / vol_rolling_mean_7',
        'market_vwap':'Sum current priced-cohort close*volume / priced volume; analytical proxy, not executable/official VWAP',
        'market_total_vol':'Sum all same-date cohort volume',
        'market_active_symbols':'Unique same-date symbols','market_active_instruments':'Unique same-date cohort instruments',
        'market_priced_volume_ton':'Same-date volume of completely priced cohorts',
        'market_unknown_price_volume_ton':'Same-date volume of incomplete-price cohorts',
        'market_price_volume_coverage':'market_priced_volume_ton / market_total_vol',
        'market_vwap_ma7':'Full seven observed market-date mean including current date',
        'market_vwap_ma30':'Full thirty observed market-date mean including current date',
        'market_momentum_7d':'market_vwap / market_vwap_ma7 - 1',
        'processing_type':'Description parser: Unwashed before Washed; else Unknown',
        'origin':'Source-description parsed origin with warehouse fallback; not authenticated origin taxonomy',
        'grade':'Description suffix digits/BA/BB else Other; not a verified quality ranking',
        'warehouse':'Normalized source warehouse cohort label',
    }
    for n in PRICE_LAGS:formulas[f'price_lag_{n}']=f'Same-instrument price shifted {n} observed rows'
    for n in PRICE_WINDOWS:
        for stat in ('mean','std','min','max'):
            formulas[f'price_rolling_{stat}_{n}']=f'{stat} of previous {n} same-instrument prices, full window; std uses ddof=1'
    assert set(formulas)==set(MODEL_INPUT_COLUMNS)
    purposes={'current_price':'Price-level persistence anchor','price_lags':'Recent instrument price path',
        'rolling_statistics':'Prior level/range/volatility','historical_returns':'Past relative movement/momentum',
        'volume':'Liquidity/activity proxy','market':'Same-date shared market regime/activity proxy',
        'calendar':'Seasonality/calendar proxy','instrument_attributes':'Cohort/domain heterogeneity',
        'observation_spacing':'Recent irregular trading gap; not future horizon'}
    result=[]
    for c in MODEL_INPUT_COLUMNS:
        group=next(g for g,cols in FEATURE_GROUPS.items() if c in cols)
        availability=('after current close and all same-date records received (assumed)' if group=='market' else
            'after current cohort close received (assumed)' if c in ('closing_price_birr','price_birr_per_kg','volume_ton') else
            'past observations plus known current date' if group in ('price_lags','rolling_statistics','historical_returns','observation_spacing') or c.startswith('vol_') else
            'current date/source cohort metadata; source publication time unverified')
        redundancy=('Exact affine copy of current price via /17' if c=='price_birr_per_kg' else
            'Potential within-group and cross-group dependence; see fold training correlation ledger; no automatic deletion')
        result.append(dict(feature=c,group=group,dtype=str(development[c].dtype),formula=formulas[c],
            availability=availability,development_n=len(development),missing_count=int(development[c].isna().sum()),
            missing_fraction=float(development[c].isna().mean()) if len(development) else None,
            predictive_purpose=purposes[group],redundancy=redundancy,
            leakage_risk='No future input by construction; actual receipt/revision clocks unverified; market features unsafe before all-date receipt' if group=='market' else
                'Historical windows exclude current price; no fill; original source revisions unknown' if group in ('price_lags','rolling_statistics','historical_returns','volume') else
                'Current information only under after-close convention; no successor metadata'))
    return result


def ablation_experiment_plan():
    configs=ablation_configurations()
    return dict(status='PROPOSED ONLY: explicit owner approval required before additional real fits',
        representative_model='Ridge direct-price, alpha=1 fixed; M02 scaling/OHE semantics; no extra tuning',
        configurations=configs,folds=3,maximum_additional_estimator_fits=len(configs)*3,
        m02_budget_unchanged=30,total_proposed_maximum_fits=30+len(configs)*3,
        optional_reuse='Only reuse 3 full-feature C02 Ridge-alpha=1 fold fits if identical inputs/code/configuration/provenance are demonstrated; then 18 additional, 48 total',
        additional_final_refits=0,execution='Sequential folds/configurations; BLAS threads=1; release each fitted pipeline',
        memory='Dense design sizes derived from training-only categories in validation evidence; solver and process peak unmeasured, not guaranteed',
        expected_execution_seconds=None,time_reason='No approved real ablation fits/timing evidence; synthetic timing is not extrapolated',
        selection='No configuration winner, feature removal or serving default chosen; empirical effects deferred to approved M06')
