"""P02 explicit, in-process inference. No discovery, activation or cache registry.

One service owns one explicitly loaded immutable version for its caller-defined
lifetime. Reuse that handle in replay; construct a new one to change versions.
Synthetic validation is explicitly separated from every production adapter.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import ArtifactReference,DatasetReference,PredictionRequest,PredictionResult
from src.feature_engineering import CUTOFF
from src.target_preparation import MODEL_INPUT_COLUMNS,select_model_inputs
from src.models.artifacts import (ArtifactStore,LoadedArtifact,TrustApproval,ArtifactError,
    ArtifactCompatibilityError,ARTIFACT_SCHEMA_VERSION,d06_dataset_contract,
    APPROVED_DATASET_ID,APPROVED_MANIFEST_SHA256)
from src.models.temporal_validation import bounded_search_plan
from src.models.prediction_availability import (PredictionUnavailable,artifact_failure,
    validate_observations,NO_MODEL_REASON)
from src.models.price_reconstruction import (MODEL_TARGETS,PRICE_UNITS,TARGET_SEMANTICS,price_details,
    FIXED_BLEND_WEIGHTS,fixed_blend_prices,DATASET_TARGET_DEFINITIONS)

INFERENCE_SCHEMA_VERSION='ecx.inference.v1'
REQUEST_FIELDS=set(PredictionRequest.__annotations__)
FIXED_BLEND_VERSION='ecx.fixed-blend.50-25-25.v1'
FIXED_BLEND_ID='fixed_50_25_25'
_recipe=bounded_search_plan()['blend']
assert FIXED_BLEND_WEIGHTS==tuple((name,_recipe[name]) for name in MODEL_TARGETS)


def unavailable(code,reason,request=None,**context):
    result=PredictionUnavailable(code,reason).result()
    result.update(current_price=None,raw_model_output=None,pred_change=None,pred_price_per_kg=None)
    if isinstance(request,dict):
        for key in ['instrument_id','observation_id','as_of']:
            value=request.get(key)
            result[key]=value if isinstance(value,str) else (value.isoformat() if isinstance(value,pd.Timestamp) and not pd.isna(value) else None)
    result.update(context)
    return result


def _date(value):
    if not isinstance(value,(str,pd.Timestamp)):raise ValueError('Explicit observation date required')
    date=pd.Timestamp(value)
    if pd.isna(date) or date.tz is not None or date!=date.normalize():raise ValueError('Date-only as-of required')
    return date


class InferenceService:
    def __init__(self,model_id,family,reference:ArtifactReference,dataset:DatasetReference,*,
                 dataset_contract=None,store=None,_synthetic_validation=False):
        self.model_id=model_id;self.family=family;self.reference=reference;self.dataset_reference=dataset
        self._namespace='synthetic' if _synthetic_validation else 'production'
        self.loaded=None;self.error=None;self.dataset=None
        try:
            if not isinstance(model_id,str) or not model_id.strip() or family not in MODEL_TARGETS:
                raise PredictionUnavailable('unsupported_model','Forecast unavailable: an explicit supported model identifier/family is required.')
            if not isinstance(reference,ArtifactReference) or reference.namespace!=self.namespace:
                raise PredictionUnavailable('untrusted_model','Forecast unavailable: synthetic or unapproved sources cannot serve production inference.')
            if not isinstance(dataset,DatasetReference) or dataset.namespace!=self.namespace:
                raise PredictionUnavailable('incompatible_model','Forecast unavailable: dataset namespace is incompatible.')
            if not isinstance(reference.trust,TrustApproval):
                raise PredictionUnavailable('untrusted_model','Forecast unavailable: model provenance is not independently approved.')
            self.dataset=json.loads(json.dumps(dataset_contract,allow_nan=False)) if dataset_contract is not None else d06_dataset_contract(dataset.path)
            if (self.dataset.get('target_definition')!=DATASET_TARGET_DEFINITIONS[self.namespace] or
                self.dataset.get('prediction_cutoff')!=CUTOFF or
                self.dataset.get('instrument_identity')!=['symbol','warehouse','production_year']):
                raise ArtifactCompatibilityError('Only the approved next-observation/identity/cutoff contract is supported')
            if self.namespace=='production' and (self.dataset.get('dataset_id')!=APPROVED_DATASET_ID
                or self.dataset.get('manifest_sha256')!=APPROVED_MANIFEST_SHA256):
                raise ArtifactCompatibilityError('Exact approved D06 provenance is required')
            if (self.dataset.get('namespace')!=self.namespace or
                (dataset.version is not None and dataset.version!=self.dataset.get('dataset_version')) or
                (dataset.schema_version is not None and dataset.schema_version!=self.dataset.get('schema_version'))):
                raise ArtifactCompatibilityError('Dataset reference/contract mismatch')
            store=ArtifactStore(reference.store_path,self.namespace) if store is None else store
            if not isinstance(store,ArtifactStore) or store.namespace!=self.namespace:
                raise PredictionUnavailable('untrusted_model','Forecast unavailable: an approved M05 artifact store is required.')
            # Actual M05 stores always expose root/versions. Dependency mocks in
            # tests may omit them; no alternative deserializer is accepted.
            root=getattr(store,'root',None)
            if isinstance(root,Path) and root!=Path(reference.store_path).absolute():
                raise ArtifactCompatibilityError('Store/reference path mismatch')
            if reference.manifest_path is not None:
                if Path(reference.manifest_path).absolute()!=store.versions/reference.version/'manifest.json':
                    raise ArtifactCompatibilityError('Manifest reference must identify the selected immutable version')
            options=dict(trust=reference.trust,dataset=self.dataset)
            if reference.selected_features is not None:options['features']=reference.selected_features
            loaded=store.load(reference.version,**options)
            if (not isinstance(loaded,LoadedArtifact) or loaded.manifest.get('namespace')!=self.namespace
                or loaded.manifest.get('schema_version')!=ARTIFACT_SCHEMA_VERSION
                or loaded.manifest.get('model_family')!=family
                or loaded.manifest.get('version')!=reference.version
                or loaded.manifest.get('dataset')!=self.dataset
                or loaded.manifest.get('target_type')!=MODEL_TARGETS[family]):
                raise ArtifactCompatibilityError('Requested family/version/target differs from approved artifact')
            self.loaded=loaded
        except PredictionUnavailable as exc:self.error=exc
        except ArtifactError as exc:self.error=artifact_failure(exc)
        except Exception:self.error=PredictionUnavailable('prediction_error','Forecast unavailable: the approved artifact configuration could not be loaded.')

    @property
    def namespace(self):return self._namespace

    @classmethod
    def synthetic_validation(cls,*args,**kwargs):
        """Explicit test/research validation only; production adapters reject it."""
        return cls(*args,**kwargs,_synthetic_validation=True)

    def _context(self):
        return dict(model_id=self.model_id if isinstance(self.model_id,str) else None,
            model_family=self.family if isinstance(self.family,str) else None,
            model_version=getattr(self.reference,'version',None),
            dataset_version=self.dataset.get('dataset_version') if isinstance(self.dataset,dict) else None,
            namespace=self.namespace,inference_schema_version=INFERENCE_SCHEMA_VERSION)

    def _validate(self,request,features):
        if not isinstance(request,dict) or set(request)-REQUEST_FIELDS:
            raise PredictionUnavailable('invalid_request','Forecast unavailable: unsupported prediction request fields.')
        if request.get('requested_model')!=self.model_id:
            raise PredictionUnavailable('incompatible_model','Forecast unavailable: requested model identity differs from the loaded version.')
        for key,reference in [('artifact',self.reference),('dataset',self.dataset_reference)]:
            if key in request and request[key]!=reference:
                raise PredictionUnavailable('incompatible_model','Forecast unavailable: request and loaded provenance differ.')
        if not isinstance(features,pd.DataFrame) or len(features)!=1 or features.columns.duplicated().any():
            raise PredictionUnavailable('incompatible_feature_schema','Forecast unavailable: exactly one unambiguous feature vector is required.')
        missing=set(MODEL_INPUT_COLUMNS)-set(features)
        if missing:raise PredictionUnavailable('missing_features','Forecast unavailable: required model features are missing.')
        if set(features)-set(MODEL_INPUT_COLUMNS):
            raise PredictionUnavailable('unexpected_features','Forecast unavailable: unexpected or future fields cannot enter model inputs.')
        if request.get('prediction_cutoff')!=CUTOFF:
            raise PredictionUnavailable('unavailable_cutoff','Forecast unavailable: validated after-close feature availability is required.')
        if (request.get('feature_instrument_id')!=request.get('instrument_id') or
            request.get('feature_observation_id')!=request.get('observation_id')):
            raise PredictionUnavailable('invalid_identity','Forecast unavailable: requested identity differs from the feature observation.')
        try:
            as_of=_date(request.get('as_of'));observed=_date(request.get('feature_observation_date'))
            if as_of!=observed:raise ValueError('As-of/feature observation differs')
            instrument=json.loads(request['instrument_id'])
            if not isinstance(instrument,list) or len(instrument)!=3:raise ValueError('Invalid instrument')
        except (ValueError,TypeError,KeyError):
            raise PredictionUnavailable('invalid_as_of','Forecast unavailable: instrument or observation-date context is invalid.')
        if request.get('price_units',PRICE_UNITS)!=PRICE_UNITS:
            raise PredictionUnavailable('incompatible_units','Forecast unavailable: price units do not match the approved dataset.')
        ordered=features.loc[:,list(MODEL_INPUT_COLUMNS)].copy()
        context=ordered.copy()
        for key,value in dict(symbol=instrument[0],instrument_id=request['instrument_id'],
            observation_id=request.get('observation_id'),trade_date=observed,
            history_observations=request.get('history_observations'),feature_eligible=request.get('feature_eligible')).items():
            context[key]=value
        validate_observations(context)
        return ordered,as_of

    def predict(self,request:PredictionRequest,features:pd.DataFrame)->PredictionResult:
        context=self._context()
        if self.error:return unavailable(self.error.code,self.error.reason,request,**context)
        try:
            if (self.loaded.manifest.get('namespace')!=self.namespace or
                self.loaded.manifest.get('model_family')!=self.family or
                self.loaded.manifest.get('version')!=self.reference.version or
                self.loaded.manifest.get('dataset')!=self.dataset or
                self.loaded.manifest.get('target_type')!=MODEL_TARGETS[self.family]):
                raise ArtifactCompatibilityError('In-memory artifact binding changed; no substitution')
            ordered,as_of=self._validate(request,features)
            raw,prices=self.loaded.predict_outputs(ordered)
            current=ordered.closing_price_birr.to_numpy(dtype=float)
            change,returns,per_kg=price_details(prices,current)
            manifest=self.loaded.manifest
            return dict(status='available',code=None,reason=None,**context,
                instrument_id=request['instrument_id'],observation_id=request['observation_id'],as_of=as_of.date().isoformat(),
                current_price=float(current[0]),raw_model_output=float(raw[0]),pred_price=float(prices[0]),
                pred_change=float(change[0]),pred_return=float(returns[0]),pred_price_per_kg=float(per_kg[0]),
                price_units=PRICE_UNITS,target_type=manifest['target_type'],target_semantics=TARGET_SEMANTICS,
                return_convention='decimal fraction, not percentage points',
                target_observation_date=None,signal=None,confidence=None,prediction_interval=None,
                provenance=dict(manifest_sha256=self.reference.trust.manifest_sha256,
                    dataset_id=self.dataset.get('dataset_id'),dataset_manifest_sha256=self.dataset.get('manifest_sha256'),
                    source_git_commit=manifest.get('source_git_commit'),pipeline_code_sha256=dict(manifest.get('code_sha256') or {}),
                    selected_features=list(manifest.get('selected_features') or []),
                    availability='Observation-date after-close/all-records-received convention; actual receipt clock unverified'))
        except PredictionUnavailable as exc:return unavailable(exc.code,exc.reason,request,**context)
        except ArtifactError as exc:
            error=artifact_failure(exc);return unavailable(error.code,error.reason,request,**context)
        except Exception:return unavailable('prediction_error','Forecast unavailable: prediction or reconstruction failed validation.',request,**context)


class FixedBlendService(InferenceService):
    """Existing M02 50/25/25 recipe applied to complete trusted M05 components.

    Not an ensemble-pickle format, tuned recipe or validated serving choice.
    Synthetic arithmetic tests do not satisfy empirical M06 validation.
    """
    def __init__(self,model_id,version,components):
        self.model_id=model_id;self.family='fixed_blend';self.version=version
        self.components=dict(components) if isinstance(components,dict) else components
        self._namespace='production';self.error=None
        if model_id!=FIXED_BLEND_ID or version!=FIXED_BLEND_VERSION:
            self.error=PredictionUnavailable('unsupported_ensemble','Forecast unavailable: no approved blending policy matches this identifier/version.')
        elif not isinstance(components,dict) or set(components)!=set(MODEL_TARGETS):
            self.error=PredictionUnavailable('missing_component','Forecast unavailable: all three fixed-blend components are required.')
        elif any(not isinstance(s,InferenceService) or s.family!=name for name,s in components.items()):
            self.error=PredictionUnavailable('incompatible_component','Forecast unavailable: fixed-blend component identities are incompatible.')
        else:
            namespaces={s.namespace for s in components.values()}
            if len(namespaces)!=1:self.error=PredictionUnavailable('untrusted_model','Forecast unavailable: production and synthetic components cannot mix.')
            else:self._namespace=next(iter(namespaces))

    def _context(self):
        return dict(model_id=self.model_id,model_family=self.family,model_version=self.version,
            namespace=self.namespace,inference_schema_version=INFERENCE_SCHEMA_VERSION)

    def predict(self,request,features):
        context=self._context()
        if self.error:return unavailable(self.error.code,self.error.reason,request,**context)
        if not isinstance(request,dict) or request.get('requested_model')!=self.model_id:
            return unavailable('incompatible_model','Forecast unavailable: requested blend differs from the explicit version.',request,**context)
        results=[]
        for family,weight in FIXED_BLEND_WEIGHTS:
            service=self.components[family]
            result=service.predict(dict(request,requested_model=service.model_id),features)
            if result['status']!='available':
                return unavailable(result['code'],result['reason'],request,failed_component=family,**context)
            results.append((weight,result))
        first=results[0][1]
        for _,result in results[1:]:
            keys=['instrument_id','observation_id','as_of','current_price','dataset_version','price_units','target_semantics','namespace']
            if any(result.get(k)!=first.get(k) for k in keys) or any(
                result['provenance'].get(k)!=first['provenance'].get(k) for k in ['dataset_id','dataset_manifest_sha256']):
                return unavailable('incompatible_component','Forecast unavailable: component observations, targets, units or dataset provenance differ.',request,**context)
        try:
            price=float(fixed_blend_prices({r['model_family']:[r['pred_price']] for _,r in results})[0])
            if not np.isfinite(price) or price<=0:raise ValueError('Invalid blend')
            change,returns,per_kg=price_details([price],[first['current_price']])
            return dict(first,**context,raw_model_output=None,pred_price=price,pred_change=float(change[0]),
                pred_return=float(returns[0]),pred_price_per_kg=float(per_kg[0]),target_type='weighted_reconstructed_prices',
                component_predictions=[dict(model_id=r['model_id'],model_version=r['model_version'],
                    target_type=r['target_type'],raw_model_output=r['raw_model_output'],pred_price=r['pred_price'],
                    weight=w,provenance=r['provenance']) for w,r in results],
                provenance=dict(policy_version=FIXED_BLEND_VERSION,weights=dict(FIXED_BLEND_WEIGHTS),
                    policy_source='M02 bounded_search_plan fixed untuned blend; empirical validation deferred to M06',
                    dataset_id=first['provenance']['dataset_id'],dataset_manifest_sha256=first['provenance']['dataset_manifest_sha256']))
        except Exception:return unavailable('prediction_error','Forecast unavailable: complete blend reconstruction failed validation.',request,**context)


def request_from_observation(row,model_id):
    """Metadata selection only; no features engineered, filled or reordered here."""
    return dict(instrument_id=row.get('instrument_id'),observation_id=row.get('observation_id'),
        feature_instrument_id=row.get('instrument_id'),feature_observation_id=row.get('observation_id'),
        as_of=row.get('trade_date'),feature_observation_date=row.get('trade_date'),requested_model=model_id,
        history_observations=row.get('history_observations'),feature_eligible=row.get('feature_eligible'),
        prediction_cutoff=row.get('prediction_cutoff'),price_units=PRICE_UNITS)


def forecast_observation(frame,model_id,service=None):
    """Shared dashboard/point adapter. Legacy/no-release inputs remain unavailable."""
    if service is None:return unavailable('no_compatible_model',NO_MODEL_REASON,model_id=model_id)
    if not isinstance(service,InferenceService) or service.namespace!='production':
        return unavailable('untrusted_model','Forecast unavailable: synthetic or unapproved sources cannot serve production inference.',model_id=model_id)
    if frame is None or frame.empty:return unavailable('missing_instrument','Forecast unavailable: no observation for the requested instrument.')
    if len(frame)!=1:return unavailable('invalid_request','Forecast unavailable: select one explicit observation.')
    request=request_from_observation(frame.iloc[0],model_id)
    try:
        validate_observations(frame)
        return service.predict(request,select_model_inputs(frame))
    except PredictionUnavailable as exc:return unavailable(exc.code,exc.reason,request,**service._context())
    except Exception:return unavailable('incompatible_feature_schema','Forecast unavailable: compatible causal model inputs are required.',request)


def prediction_series(frame,model_id,service):
    """No filtering/filling or partial successful population in trading/research."""
    if frame is None or frame.empty:raise PredictionUnavailable('missing_instrument','Forecast unavailable: no observations for the requested instrument.')
    if not isinstance(service,InferenceService) or service.namespace!='production':
        raise PredictionUnavailable('untrusted_model','Forecast unavailable: synthetic or unapproved sources cannot serve production inference.')
    validate_observations(frame)
    results=[forecast_observation(frame.iloc[[i]],model_id,service) for i in range(len(frame))]
    for result in results:
        if result['status']!='available':raise PredictionUnavailable(result['code'],result['reason'])
    return pd.Series([r['pred_price'] for r in results],index=frame.index,name='ml_pred_price')
