"""Verified M05 target representations; binary64 arithmetic without clipping.

ETB/feresula is the project's code-defined reported-close proxy (17 kg), not
independent confirmation of exchange units. No difference/return artifact exists.
"""
import numpy as np

MODEL_TARGETS={'ridge':'direct_price','random_forest':'price_ratio','xgboost':'price_ratio'}
PRICE_UNITS='ETB/feresula (17 kg; code-defined reported-close proxy)'
TARGET_SEMANTICS='next observed price of the same symbol/warehouse/production-year instrument; never skip/fill'
KG_PER_FERESULA=17.0
FIXED_BLEND_WEIGHTS=(('ridge',.5),('random_forest',.25),('xgboost',.25))
# Exact v1 declarations verified from D06 and M05's synthetic fixture descriptor.
DATASET_TARGET_DEFINITIONS={
    'production':'Immediate next observed same-instrument cohort, including unpriced successor; never skip/fill',
    'synthetic':'Immediate next observed same-instrument fixture price; including unpriced successor; no skipping/filling',
}


def fixed_blend_prices(components):
    if set(components)!=set(MODEL_TARGETS):raise ValueError('All three fixed-blend components required')
    result=None
    with np.errstate(over='raise',invalid='raise'):
        for family,weight in FIXED_BLEND_WEIGHTS:
            values=np.asarray(components[family],dtype=float)
            if values.ndim!=1 or not np.isfinite(values).all() or not (values>0).all():raise ValueError('Invalid component prices')
            if result is not None and values.shape!=result.shape:raise ValueError('Unaligned component prices')
            term=weight*values
            result=term if result is None else result+term
    if not np.isfinite(result).all() or not (result>0).all():raise ValueError('Invalid fixed blend')
    return result


def reconstruct_prices(raw,current,target_type):
    if target_type not in ('direct_price','price_ratio'):
        raise ValueError('Unsupported artifact target representation; difference and return targets are not approved')
    raw=np.asarray(raw,dtype=float);current=np.asarray(current,dtype=float)
    if raw.ndim!=1 or current.shape!=raw.shape or not np.isfinite(raw).all() or not np.isfinite(current).all():
        raise ValueError('Equal finite one-dimensional output/current-price vectors required')
    if not (current>0).all() or not (raw>0).all():raise ValueError('Positive current price and valid raw price/ratio required')
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        result=raw.copy() if target_type=='direct_price' else raw*current
    if not np.isfinite(result).all() or not (result>0).all():raise ValueError('Invalid reconstructed price')
    return result


def price_details(prices,current):
    prices=np.asarray(prices,dtype=float);current=np.asarray(current,dtype=float)
    if prices.shape!=current.shape or prices.ndim!=1:raise ValueError('Aligned prices required')
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        change=prices-current
        returns=change/current
        per_kg=prices/KG_PER_FERESULA
    if not all(np.isfinite(v).all() for v in [change,returns,per_kg]) or not (per_kg>0).all():
        raise ValueError('Unrepresentable price change, return or unit conversion')
    return change,returns,per_kg
