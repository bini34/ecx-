"""Shared legacy-history reads only; never activate D06 or substitute a model."""
import pandas as pd

from src.contracts import DatasetReference
from src.paths import PATHS,require_file

LEGACY_CLEANED=DatasetReference(PATHS.legacy_cleaned,'legacy')
LEGACY_FEATURES=DatasetReference(PATHS.legacy_features,'legacy')


def load_legacy_history(reference=LEGACY_CLEANED):
    if not isinstance(reference,DatasetReference) or reference.namespace!='legacy':
        raise ValueError('Use the manifest-backed D06 loader for versioned datasets')
    path=require_file(reference.path)
    if (path.parent/'manifest.json').is_file():
        raise ValueError('Manifest-backed exports require the D06 schema/null-token loader')
    result=pd.read_csv(path)
    result['trade_date']=pd.to_datetime(result['trade_date'])
    return result


def symbol_window(frame,symbol,start_date=None):
    """Existing legacy symbol/date slice, not a claim of full instrument identity."""
    result=frame[frame.symbol.eq(symbol)].sort_values('trade_date').reset_index(drop=True)
    if start_date:
        dates=pd.to_datetime(result.trade_date)
        result=result.loc[dates.ge(pd.Timestamp(start_date))].reset_index(drop=True)
    return result
