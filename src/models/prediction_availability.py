"""P01 explicit failures and a narrow guard around an already configured M05 store.

No model discovery, default selection, trust provisioning, feature engineering,
caching or serving-service architecture here. Those remain P02/B01/B02 work.
"""
import json
import numpy as np
import pandas as pd

from src.feature_engineering import MIN_HISTORY
from src.target_preparation import MODEL_INPUT_COLUMNS,CATEGORICAL_INPUTS
from src.models.evaluation import persistence_predictions
from src.contracts import PredictionResult
from src.models.artifacts import (ArtifactStore,TrustApproval,LoadedArtifact,ArtifactError,
    ArtifactTrustError,ArtifactIntegrityError,ArtifactSchemaError,ArtifactCompatibilityError,
    ArtifactNotFoundError,ArtifactDeserializationError,ARTIFACT_SCHEMA_VERSION,
    APPROVED_DATASET_ID,APPROVED_MANIFEST_SHA256)

NO_MODEL_REASON='Forecast unavailable: no compatible trained model is available.'


class PredictionUnavailable(ArtifactError):
    def __init__(self,code,reason):
        self.code=code;self.reason=reason
        super().__init__(reason)

    def result(self)->PredictionResult:
        return dict(status='unavailable',code=self.code,reason=self.reason,pred_price=None,
            pred_return=None,signal=None,confidence=None,prediction_interval=None)


def no_production_models():
    """Deliberate P01 gate: no legacy load, auto-trust or synthetic discovery."""
    return {},PredictionUnavailable('no_compatible_model',NO_MODEL_REASON).result()


def artifact_failure(error):
    if isinstance(error,ArtifactTrustError):return PredictionUnavailable('untrusted_model','Forecast unavailable: model provenance is not independently approved.')
    if isinstance(error,ArtifactIntegrityError):return PredictionUnavailable('corrupt_artifact','Forecast unavailable: model integrity verification failed.')
    if isinstance(error,ArtifactNotFoundError):return PredictionUnavailable('missing_artifact','Forecast unavailable: a required model artifact or manifest is missing.')
    if isinstance(error,ArtifactSchemaError):return PredictionUnavailable('invalid_artifact_schema','Forecast unavailable: the model manifest is invalid.')
    if isinstance(error,ArtifactCompatibilityError):return PredictionUnavailable('incompatible_model','Forecast unavailable: the model is incompatible with the input contract.')
    if isinstance(error,ArtifactDeserializationError):return PredictionUnavailable('model_load_error','Forecast unavailable: the approved model could not be loaded.')
    return PredictionUnavailable('prediction_error','Forecast unavailable: model prediction or validation failed.')


def validate_observations(frame,*,model_inputs_required=True):
    if frame is None or frame.empty:raise PredictionUnavailable('missing_instrument','Forecast unavailable: no observations for the requested instrument.')
    keys={'symbol','warehouse','production_year','trade_date','instrument_id','observation_id'}
    if keys-set(frame):raise PredictionUnavailable('incompatible_feature_schema','Forecast unavailable: instrument-aware validated observations are required.')
    if frame[list(keys)].isna().any().any() or frame.observation_id.duplicated().any():
        raise PredictionUnavailable('invalid_identity','Forecast unavailable: observation identity is missing or ambiguous.')
    try:
        dates=pd.to_datetime(frame.trade_date,errors='raise')
        if dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all():raise ValueError('Date-only required')
        for r,date in zip(frame.itertuples(),dates):
            if not np.isfinite(r.production_year) or int(r.production_year)!=r.production_year:raise ValueError('Invalid year')
            instrument=json.dumps([r.symbol,r.warehouse,int(r.production_year)],ensure_ascii=False,separators=(',',':'))
            observation=json.dumps([date.date().isoformat(),r.symbol,r.warehouse,int(r.production_year)],ensure_ascii=False,separators=(',',':'))
            if r.instrument_id!=instrument or r.observation_id!=observation:raise ValueError('Identity mismatch')
    except (TypeError,ValueError,AttributeError) as exc:
        raise PredictionUnavailable('invalid_identity','Forecast unavailable: instrument/date identity validation failed.') from exc
    if frame.instrument_id.nunique()!=1:raise PredictionUnavailable('mixed_instruments','Forecast unavailable: select one instrument; observations cannot be substituted or pooled.')
    if 'closing_price_birr' not in frame or frame.closing_price_birr.isna().any():
        raise PredictionUnavailable('missing_current_price','Forecast unavailable: the current instrument price is unknown.')
    if not pd.api.types.is_numeric_dtype(frame.closing_price_birr) or not (np.isfinite(frame.closing_price_birr)&frame.closing_price_birr.gt(0)).all():
        raise PredictionUnavailable('invalid_current_price','Forecast unavailable: the current instrument price is invalid.')
    if not model_inputs_required:return
    if set(MODEL_INPUT_COLUMNS)-set(frame):raise PredictionUnavailable('missing_features','Forecast unavailable: required model features are missing.')
    if 'history_observations' not in frame or 'feature_eligible' not in frame:
        raise PredictionUnavailable('incompatible_feature_schema','Forecast unavailable: validated feature availability metadata is required.')
    history=pd.to_numeric(frame.history_observations,errors='coerce')
    if history.isna().any() or not np.isfinite(history).all() or history.mod(1).ne(0).any() or history.lt(MIN_HISTORY).any():
        raise PredictionUnavailable('insufficient_history','Forecast unavailable: insufficient historical observations.')
    if not pd.api.types.is_bool_dtype(frame.feature_eligible) or frame.feature_eligible.isna().any() or not frame.feature_eligible.eq(True).all():
        raise PredictionUnavailable('ineligible_features','Forecast unavailable: required historical or market features are unavailable.')
    for c in MODEL_INPUT_COLUMNS:
        s=frame[c]
        if c in CATEGORICAL_INPUTS:
            valid=not s.isna().any() and s.map(lambda value:isinstance(value,str) and bool(value.strip())).all()
        else:valid=pd.api.types.is_numeric_dtype(s) and np.isfinite(s.to_numpy(dtype=float)).all()
        if not valid:raise PredictionUnavailable('invalid_model_input','Forecast unavailable: model input validation failed.')


def ridge_prices_from_configured_store(frame,*,artifact_store=None,trust=None,dataset=None):
    """Optional explicit M05 dependency injection; no registry/discovery/migration."""
    if frame is None or frame.empty:raise PredictionUnavailable('missing_instrument','Forecast unavailable: no observations for the requested instrument.')
    if artifact_store is None:raise PredictionUnavailable('no_compatible_model',NO_MODEL_REASON)
    if not isinstance(artifact_store,ArtifactStore) or artifact_store.namespace!='production':
        raise PredictionUnavailable('untrusted_model','Forecast unavailable: synthetic or unapproved model sources cannot serve ML forecasts.')
    if not isinstance(trust,TrustApproval):raise PredictionUnavailable('untrusted_model','Forecast unavailable: model provenance is not independently approved.')
    if not isinstance(dataset,dict) or dataset.get('namespace')!='production' or dataset.get('dataset_id')!=APPROVED_DATASET_ID or dataset.get('manifest_sha256')!=APPROVED_MANIFEST_SHA256:
        raise PredictionUnavailable('incompatible_model','Forecast unavailable: the model dataset contract is incompatible.')
    validate_observations(frame)
    from src.contracts import ArtifactReference,DatasetReference
    from src.paths import PATHS
    from src.models.inference import InferenceService,prediction_series
    reference=ArtifactReference(getattr(artifact_store,'root',PATHS.model_artifacts),trust.version,'production',trust)
    dataset_ref=DatasetReference(PATHS.approved_dataset,'production',dataset.get('dataset_version'),dataset.get('schema_version'))
    service=InferenceService('ridge','ridge',reference,dataset_ref,dataset_contract=dataset,store=artifact_store)
    return prediction_series(frame,'ridge',service)


def explicit_persistence_forecast(frame):
    """Explicit benchmark only; never called as an ML-error fallback."""
    validate_observations(frame,model_inputs_required=False)
    row=frame.sort_values('trade_date').iloc[[-1]]
    value=float(persistence_predictions(row).prediction.iloc[0])
    return dict(status='available',kind='persistence',label='Persistence benchmark (not a trained ML model)',
        instrument_id=row.instrument_id.iloc[0],pred_price=value,pred_return=0.,
        horizon='next observed same-instrument price',confidence=None,prediction_interval=None)
