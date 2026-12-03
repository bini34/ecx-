"""M05 immutable, explicitly trusted full-pipeline artifacts.

Joblib/pickle executes code. A checksum is NOT authenticity. TrustApproval must
come from an independently trusted publisher/review, never from package files.
Stores assume an access-controlled local filesystem and cooperating writers.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
import hashlib
import hmac
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import uuid
import warnings
from importlib.metadata import version as package_version, PackageNotFoundError

import joblib
import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.dataset_pipeline import ROOT, SCHEMA_VERSION, load_versioned_dataset
from src.target_preparation import MODEL_INPUT_COLUMNS, CATEGORICAL_INPUTS
from src.models.temporal_validation import (APPROVED_DATASET_ID,APPROVED_MANIFEST_SHA256,
    model_inputs,DEFAULT_DATASET)
from src.models.feature_diagnostics import select_ablation_inputs,validate_columns
from src.models.price_reconstruction import MODEL_TARGETS,reconstruct_prices

ARTIFACT_SCHEMA_VERSION='ecx.model-artifact.v1'
POINTER_SCHEMA_VERSION='ecx.model-pointer.v1'
MAX_MANIFEST_BYTES=2*1024*1024
MAX_PAYLOAD_BYTES=256*1024*1024
CODE_FILES=('src/models/artifacts.py','src/models/temporal_validation.py',
    'src/models/feature_diagnostics.py','src/feature_engineering.py','src/target_preparation.py','requirements.lock.txt',
    'src/models/price_reconstruction.py')
INPUT_CONTRACT=[dict(name=c,kind='category' if c in CATEGORICAL_INPUTS else 'finite_numeric') for c in MODEL_INPUT_COLUMNS]
FAMILIES={'ridge':('sklearn.linear_model._ridge','Ridge'),
    'random_forest':('sklearn.ensemble._forest','RandomForestRegressor'),
    'xgboost':('xgboost.sklearn','XGBRegressor')}
TARGETS=MODEL_TARGETS


class ArtifactError(RuntimeError):
    """Base for explicit loader/publication failures; never return a fallback."""
class ArtifactNotFoundError(ArtifactError):pass
class ArtifactTrustError(ArtifactError):pass
class ArtifactIntegrityError(ArtifactError):pass
class ArtifactSchemaError(ArtifactError):pass
class ArtifactCompatibilityError(ArtifactError):pass
class LegacyArtifactError(ArtifactCompatibilityError):pass
class ArtifactPublicationError(ArtifactError):pass
class ArtifactDeserializationError(ArtifactError):pass
class ArtifactPredictionError(ArtifactError):pass


def _object(properties):
    return dict(type='object',properties=properties,required=list(properties),additionalProperties=False)


MANIFEST_SCHEMA=_object({
    'schema_version':{'const':ARTIFACT_SCHEMA_VERSION},
    'namespace':{'enum':['synthetic','production']},'version':{'type':'string'},
    'created_at_utc':{'type':'string'},'model_family':{'enum':list(FAMILIES)},
    'target_type':{'enum':['direct_price','price_ratio']},
    'dataset':{'type':'object'},'input_contract':{'const':INPUT_CONTRACT},
    'selected_features':{'type':'array','items':{'enum':list(MODEL_INPUT_COLUMNS)},'minItems':1,'uniqueItems':True},
    'pipeline':{'type':'object'},'training':_object({
        'n':{'type':'integer','minimum':1},'feature_date_range':{'type':'array','minItems':2,'maxItems':2},
        'target_date_range':{'type':'array','minItems':2,'maxItems':2},'cutoff':{'type':'string'},
        'membership_sha256':{'type':'string','pattern':'^[a-f0-9]{64}$'},
        'order_sha256':{'type':'string','pattern':'^[a-f0-9]{64}$'},'seed':{'const':42}}),
    'source_git_commit':{'type':'string','pattern':'^[a-f0-9]{40}$'},
    'code_hash_policy':{'const':'UTF-8 source bytes with CRLF normalized to LF'},
    'code_sha256':{'type':'object'},'training_code_sha256':{'type':'object','minProperties':1,
        'additionalProperties':{'type':'string','pattern':'^[a-f0-9]{64}$'}},
    'dependencies':{'type':'object'},'metrics':{'type':'object'},
    'serialization_parity':_object({'probe_n':{'type':'integer','minimum':1},
        'rtol':{'const':1e-12},'atol':{'const':1e-10},'passed':{'const':True}}),
    'payload':_object({'filename':{'const':'pipeline.joblib'},'format':{'const':'joblib-pickle-protocol5-compressed'},
        'sha256':{'type':'string','pattern':'^[a-f0-9]{64}$'},
        'bytes':{'type':'integer','minimum':1,'maximum':MAX_PAYLOAD_BYTES}}),
})


def _digest(data):return hashlib.sha256(data).hexdigest()


def _features(columns):
    try:return list(validate_columns(columns))
    except (ValueError,TypeError) as exc:raise ArtifactCompatibilityError('Expected canonical approved feature subset') from exc


def _json_bytes(value):
    try:return (json.dumps(value,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8')
    except (TypeError,ValueError) as exc:raise ArtifactSchemaError('Manifest/provenance must be finite JSON values; undefined metrics use null') from exc


def _unique_object(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise ValueError('Duplicate JSON key')
        result[key]=value
    return result


def _parse_json(data):
    try:
        return json.loads(data,object_pairs_hook=_unique_object,
            parse_constant=lambda value:(_ for _ in ()).throw(ValueError('Nonfinite JSON constant')))
    except (ValueError,UnicodeError) as exc:
        raise ArtifactSchemaError('Invalid UTF-8 JSON, duplicate key or nonfinite constant') from exc


def _slug(value):
    if (not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}',value)
            or value.endswith('.') or value.split('.')[0].upper() in
            {'CON','PRN','AUX','NUL',*[f'COM{i}' for i in range(1,10)],*[f'LPT{i}' for i in range(1,10)]}):
        raise ArtifactSchemaError('Version must be a safe nonreserved identifier, not a path')
    return value


def _safe_path(path):
    path=Path(path).absolute()
    for part in (path,*path.parents):
        if part.is_symlink() or (hasattr(part,'is_junction') and part.is_junction()):
            raise ArtifactIntegrityError('Artifact paths cannot traverse symlinks or junctions')
    return path.resolve()


def _read_bounded(path,limit):
    _safe_path(path)
    try:
        with path.open('rb') as stream:data=stream.read(limit+1)
    except FileNotFoundError as exc:raise ArtifactNotFoundError(f'Required artifact file missing: {path.name}') from exc
    except OSError as exc:raise ArtifactIntegrityError(f'Cannot read artifact file: {path.name}') from exc
    if len(data)>limit:raise ArtifactIntegrityError(f'Artifact file exceeds configured bound: {path.name}')
    return data


def dependency_versions(family):
    packages=['numpy','pandas','scipy','scikit-learn','joblib']+(['xgboost'] if family=='xgboost' else [])
    try:
        return dict(python=platform.python_version(),implementation=platform.python_implementation(),
            pointer_bits=struct.calcsize('P')*8,**{p:package_version(p) for p in packages})
    except PackageNotFoundError as exc:raise ArtifactCompatibilityError('Required serialized-pipeline dependency is not installed') from exc


def code_hashes():
    try:return {p:_digest((ROOT/p).read_bytes().replace(b'\r\n',b'\n')) for p in CODE_FILES}
    except OSError as exc:raise ArtifactCompatibilityError('Required pipeline source/lock is unavailable for compatibility verification') from exc


def _training_code_hashes(files):
    if not isinstance(files,(list,tuple)) or not files or len(set(files))!=len(files):raise ArtifactSchemaError('Actual training-driver source files required')
    hashes={}
    for name in files:
        path=Path(name)
        if path.is_absolute() or '..' in path.parts or path.suffix!='.py' or path.as_posix()!=name:
            raise ArtifactSchemaError('Training code paths must be repository-relative Python files')
        actual=_safe_path(ROOT/path)
        if not actual.is_relative_to(ROOT.resolve()):raise ArtifactSchemaError('Training code outside repository')
        try:hashes[name]=_digest(actual.read_bytes().replace(b'\r\n',b'\n'))
        except OSError as exc:raise ArtifactSchemaError('Training-driver source unavailable') from exc
    return hashes


def _validate_dataset(dataset):
    keys={'namespace','dataset_version','dataset_id','manifest_sha256','schema_version',
          'source_sha256','instrument_identity','target_definition','prediction_cutoff'}
    if not isinstance(dataset,dict) or set(dataset)!=keys:raise ArtifactSchemaError('Incomplete dataset provenance contract')
    if dataset['namespace'] not in ('synthetic','production') or dataset['schema_version']!=SCHEMA_VERSION:
        raise ArtifactCompatibilityError('Unsupported dataset namespace/schema')
    if dataset['namespace']=='production' and (dataset['dataset_id']!=APPROVED_DATASET_ID
            or dataset['manifest_sha256']!=APPROVED_MANIFEST_SHA256):
        raise ArtifactCompatibilityError('Production artifacts require the exact approved D06 dataset snapshot')
    for key in ['dataset_id','manifest_sha256','source_sha256']:
        if not isinstance(dataset[key],str) or not re.fullmatch('[a-f0-9]{64}',dataset[key]):
            raise ArtifactSchemaError('Dataset fingerprints must be SHA-256 values')
    if (dataset['instrument_identity']!=['symbol','warehouse','production_year']
            or dataset['prediction_cutoff']!='after_close_all_records_received'
            or not isinstance(dataset['target_definition'],str) or not dataset['target_definition'].strip()
            or not isinstance(dataset['dataset_version'],str) or not dataset['dataset_version'].strip()):
        raise ArtifactCompatibilityError('Incompatible dataset identity/target/availability contract')


def d06_dataset_contract(folder=DEFAULT_DATASET):
    """Read-only exact D06 verification; no model loading or wide data frames."""
    folder=Path(folder)
    raw=_read_bounded(folder/'manifest.json',MAX_MANIFEST_BYTES)
    if _digest(raw)!=APPROVED_MANIFEST_SHA256:raise ArtifactCompatibilityError('D06 manifest is not the approved snapshot')
    m=_parse_json(raw)
    if m['dataset_id']!=APPROVED_DATASET_ID or m['model_input_allowlist']!=list(MODEL_INPUT_COLUMNS):
        raise ArtifactCompatibilityError('D06 dataset identity/input allowlist mismatch')
    files=dict(m['auxiliary_files'])
    for spec in m['artifacts'].values():files.update(spec['files'])
    for name,digest in files.items():
        if Path(name).name!=name:raise ArtifactSchemaError('Invalid D06 artifact filename')
        # Streaming hashes avoid holding XLSX/CSV payloads in memory.
        _safe_path(folder/name);h=hashlib.sha256()
        try:
            with (folder/name).open('rb') as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
        except OSError as exc:raise ArtifactIntegrityError(f'Cannot verify D06 payload: {name}') from exc
        if h.hexdigest()!=digest:raise ArtifactIntegrityError(f'D06 checksum mismatch: {name}')
    result=dict(namespace='production',dataset_version=m['dataset_version'],dataset_id=m['dataset_id'],
        manifest_sha256=_digest(raw),schema_version=m['schema_version'],source_sha256=m['source']['sha256'],
        instrument_identity=m['instrument_identity'],target_definition=m['target_definition'],prediction_cutoff=m['prediction_cutoff'])
    _validate_dataset(result)
    return result


def synthetic_dataset_contract(frame,version='synthetic-m05-v1'):
    """Only for locally constructed fixtures, never relabeled as ECX training."""
    source=frame.to_csv(index=False,float_format='%.17g',date_format='%Y-%m-%d').encode('utf-8')
    result=dict(namespace='synthetic',dataset_version=version,dataset_id=_digest(source),
        manifest_sha256='',schema_version=SCHEMA_VERSION,source_sha256=_digest(source),
        instrument_identity=['symbol','warehouse','production_year'],
        target_definition='Immediate next observed same-instrument fixture price; including unpriced successor; no skipping/filling',
        prediction_cutoff='after_close_all_records_received')
    result['manifest_sha256']=_digest(_json_bytes({k:v for k,v in result.items() if k!='manifest_sha256'}))
    _validate_dataset(result)
    return result


def _plain(value):
    if isinstance(value,np.generic):value=value.item()
    if isinstance(value,float) and not np.isfinite(value):return {'nonfinite_parameter':str(value)}
    if value is None or isinstance(value,(str,int,float,bool)):return value
    if isinstance(value,(list,tuple,np.ndarray)):return [_plain(v) for v in value]
    if isinstance(value,dict):return {str(k):_plain(v) for k,v in value.items()}
    raise ArtifactSchemaError('Unsupported non-JSON estimator parameter; custom callbacks/objects not supported')


def _pipeline_summary(pipeline,features,family):
    if type(pipeline) is not Pipeline or list(pipeline.named_steps)!=['inputs','preprocess','model']:
        raise ArtifactCompatibilityError('A complete approved inputs/preprocess/model Pipeline is required')
    selector,processor,model=(pipeline.named_steps[k] for k in ('inputs','preprocess','model'))
    if type(selector) is not FunctionTransformer or type(processor) is not ColumnTransformer:
        raise ArtifactCompatibilityError('Unsupported preprocessing topology')
    function=selector.func
    if function is model_inputs:
        if features!=list(MODEL_INPUT_COLUMNS):raise ArtifactCompatibilityError('Full selector has a different feature schema')
    elif isinstance(function,partial) and function.func is select_ablation_inputs:
        if function.args or set(function.keywords)!={'columns'} or list(validate_columns(function.keywords['columns']))!=features:
            raise ArtifactCompatibilityError('Ablation selector columns disagree with manifest')
    else:raise ArtifactCompatibilityError('Unknown input selector; lambdas/custom selectors are not supported')
    if (type(model).__module__,type(model).__name__)!=FAMILIES[family]:raise ArtifactCompatibilityError('Estimator family does not match target contract')
    try:check_is_fitted(model);check_is_fitted(processor)
    except Exception as exc:raise ArtifactCompatibilityError('Fitted model AND preprocessing required') from exc
    numeric=[c for c in features if c not in CATEGORICAL_INPUTS];cats=[c for c in features if c in CATEGORICAL_INPUTS]
    wanted=(['numeric'] if numeric else [])+(['categories'] if cats else [])
    actual=[(n,t,list(cols)) for n,t,cols in processor.transformers if len(cols)]
    if [v[0] for v in actual]!=wanted or processor.remainder!='drop' or processor.sparse_threshold!=0:
        raise ArtifactCompatibilityError('Unsupported transformer ordering/remainder/sparsity')
    preprocessing={}
    for name,original,columns in actual:
        fitted=processor.named_transformers_[name]
        if name=='numeric':
            if columns!=numeric:raise ArtifactCompatibilityError('Numeric feature order mismatch')
            if family=='ridge':
                if type(fitted) is not StandardScaler or not fitted.with_mean or not fitted.with_std:
                    raise ArtifactCompatibilityError('Ridge requires fitted numeric StandardScaler')
                preprocessing['numeric']=dict(kind='StandardScaler',mean=_plain(fitted.mean_),scale=_plain(fitted.scale_),
                    variance=_plain(fitted.var_),samples_seen=_plain(fitted.n_samples_seen_))
            else:
                if not isinstance(original,str) or original!='passthrough':raise ArtifactCompatibilityError('Tree numeric passthrough required')
                preprocessing['numeric']=dict(kind='passthrough')
        else:
            if (columns!=cats or type(fitted) is not OneHotEncoder or fitted.handle_unknown!='ignore'
                    or fitted.sparse_output or fitted.drop is not None or fitted.min_frequency is not None or fitted.max_categories is not None
                    or not isinstance(fitted.categories,str) or fitted.categories!='auto' or fitted.feature_name_combiner!='concat'):
                raise ArtifactCompatibilityError('Train-only ungrouped dense one-hot schema required')
            preprocessing['categories']=dict(kind='OneHotEncoder',categories=_plain(fitted.categories_))
    names=processor.get_feature_names_out().tolist()
    if (not names or len(names)!=int(model.n_features_in_) or processor.n_features_in_!=len(features)
            or processor.feature_names_in_.tolist()!=features):raise ArtifactCompatibilityError('Input/encoded estimator dimension mismatch')
    return dict(encoded_features=names,encoded_feature_count=len(names),preprocessing=preprocessing,
        estimator_parameters=_plain(model.get_params(deep=False)))


def _validate_pipeline_metadata(manifest):
    try:
        summary=manifest['pipeline'];features=manifest['selected_features']
        if set(summary)!={'encoded_features','encoded_feature_count','preprocessing','estimator_parameters'}:raise ValueError('Invalid pipeline fields')
        numeric=[c for c in features if c not in CATEGORICAL_INPUTS];cats=[c for c in features if c in CATEGORICAL_INPUTS]
        state=summary['preprocessing'];expected=['numeric__'+c for c in numeric]
        if set(state)!=({'numeric'} if numeric else set())|({'categories'} if cats else set()):raise ValueError('Invalid preprocessing fields')
        if numeric:
            if manifest['model_family']=='ridge':
                scaler=state['numeric']
                if set(scaler)!={'kind','mean','scale','variance','samples_seen'} or scaler['kind']!='StandardScaler' or scaler['samples_seen']!=manifest['training']['n']:
                    raise ValueError('Invalid scaler contract')
                for key in ['mean','scale','variance']:
                    values=np.asarray(scaler[key],dtype=float)
                    if values.shape!=(len(numeric),) or not np.isfinite(values).all():raise ValueError('Invalid scaler values')
                if min(scaler['scale'])<=0 or min(scaler['variance'])<0:raise ValueError('Invalid scaler scale/variance')
            elif state['numeric']!={'kind':'passthrough'}:raise ValueError('Invalid tree numeric contract')
        if cats:
            category=state['categories']
            if set(category)!={'kind','categories'} or category['kind']!='OneHotEncoder' or len(category['categories'])!=len(cats):raise ValueError('Invalid category schema')
            for c,levels in zip(cats,category['categories']):
                if not levels or not all(isinstance(v,str) and v.strip() for v in levels) or len(set(levels))!=len(levels):raise ValueError('Invalid training categories')
                expected.extend('categories__'+c+'_'+v for v in levels)
        if summary['encoded_features']!=expected or summary['encoded_feature_count']!=len(expected) or not isinstance(summary['estimator_parameters'],dict):
            raise ValueError('Encoded schema/estimator dimensions disagree')
    except (ValueError,TypeError,KeyError) as exc:raise ArtifactCompatibilityError('Fitted preprocessing metadata is inconsistent with feature schema') from exc


def _training_summary(frame,cutoff):
    needed=set(MODEL_INPUT_COLUMNS)|{'observation_id','feature_observation_date','target_observation_date'}
    if needed-set(frame) or frame.empty or frame.observation_id.isna().any() or frame.observation_id.duplicated().any():
        raise ArtifactSchemaError('Nonempty feature-complete unique training observations required')
    try:
        model_inputs(frame)
        boundary=pd.Timestamp(cutoff)
        f,t=(pd.to_datetime(frame[c]) for c in ('feature_observation_date','target_observation_date'))
        if (pd.isna(boundary) or boundary.tz is not None or boundary!=boundary.normalize() or boundary>pd.Timestamp('2025-01-01')
                or f.isna().any() or t.isna().any() or not (f.lt(boundary)&t.lt(boundary)&t.gt(f)).all()):
            raise ValueError('Invalid training dates')
    except (ValueError,TypeError) as exc:
        raise ArtifactCompatibilityError('Finite full inputs and purged development training dates required; heldout training forbidden') from exc
    return dict(n=len(frame),feature_date_range=[str(f.min().date()),str(f.max().date())],
        target_date_range=[str(t.min().date()),str(t.max().date())],cutoff=str(boundary.date()),
        membership_sha256=_digest('\n'.join(sorted(frame.observation_id)).encode('utf-8')),
        order_sha256=_digest('\n'.join(frame.observation_id).encode('utf-8')),seed=42)


def _production_training_guard(frame,dataset,cutoff):
    # Synthetic fixtures cannot be promoted merely by choosing another output
    # folder/context label. Bind publication to the approved D06 training rows.
    if 'source_file_sha256' not in frame or not frame.source_file_sha256.eq(dataset['source_sha256']).all():
        raise ArtifactCompatibilityError('Production publication requires verified D06 source lineage; synthetic promotion rejected')
    if dataset!=d06_dataset_contract():raise ArtifactCompatibilityError('Production dataset provenance differs from approved D06')
    reference=load_versioned_dataset(DEFAULT_DATASET,'train')
    boundary=pd.Timestamp(cutoff)
    reference=reference[reference.feature_observation_date.lt(boundary)&reference.target_observation_date.lt(boundary)]
    if set(frame.observation_id)!=set(reference.observation_id):raise ArtifactCompatibilityError('Production training membership differs from approved dated split')
    columns=list(MODEL_INPUT_COLUMNS)+['feature_observation_date','target_observation_date','target_price_t_plus_1','target_price_ratio']
    try:
        pd.testing.assert_frame_equal(frame.set_index('observation_id').sort_index()[columns],
            reference.set_index('observation_id').sort_index()[columns],check_dtype=False,check_exact=True)
    except (AssertionError,KeyError) as exc:raise ArtifactCompatibilityError('Production training values differ from approved D06') from exc


def _deserialize(payload):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error',InconsistentVersionWarning)
            return joblib.load(io.BytesIO(payload))
    except Exception as exc:raise ArtifactDeserializationError('Verified trusted pipeline could not be deserialized; no fallback') from exc


@dataclass(frozen=True)
class TrustApproval:
    namespace:str
    version:str
    manifest_sha256:str
    provenance:str

    def validate(self,namespace,version):
        if (self.namespace!=namespace or self.version!=version or not isinstance(self.provenance,str) or not self.provenance.strip()
                or not isinstance(self.manifest_sha256,str) or not re.fullmatch('[a-f0-9]{64}',self.manifest_sha256)):
            raise ArtifactTrustError('Explicit independently trusted provenance and matching manifest pin required; checksum alone is not authenticity')


@dataclass
class LoadedArtifact:
    manifest:dict
    pipeline:Pipeline

    def predict_outputs(self,frame):
        try:
            if frame.empty:raise ValueError('No prediction observations')
            for item in INPUT_CONTRACT:
                c=item['name']
                if c not in frame:raise ValueError('Missing approved input')
                if item['kind']=='finite_numeric':
                    if not pd.api.types.is_numeric_dtype(frame[c]) or not np.isfinite(frame[c].to_numpy(dtype=float)).all():raise ValueError('Invalid numeric input')
                elif frame[c].isna().any() or not frame[c].map(lambda value:isinstance(value,str) and bool(value.strip())).all():
                    raise ValueError('Invalid categorical input')
            if not frame.closing_price_birr.gt(0).all():raise ValueError('Current price must be positive')
            predictions=np.asarray(self.pipeline.predict(frame),dtype=float)
            if predictions.shape!=(len(frame),) or not np.isfinite(predictions).all() or not (predictions>0).all():
                raise ValueError('Invalid raw model outputs')
            prices=reconstruct_prices(predictions,frame.closing_price_birr.to_numpy(dtype=float),self.manifest['target_type'])
            return predictions,prices
        except Exception as exc:raise ArtifactPredictionError('Artifact prediction failed validation; no synthetic or legacy fallback') from exc

    def predict_prices(self,frame):
        return self.predict_outputs(frame)[1]


class ArtifactStore:
    def __init__(self,root,namespace='production'):
        if namespace not in ('production','synthetic'):raise ArtifactSchemaError('Unknown artifact namespace')
        self.root=_safe_path(root);self.namespace=namespace
        legacy=(ROOT/'models/saved').resolve()
        if self.root.suffix in ('.joblib','.pkl','.pickle') or self.root==legacy or legacy in self.root.parents:
            raise LegacyArtifactError('Legacy estimator/encoder files are incompatible; require a trusted versioned complete pipeline')
        if namespace=='synthetic' and ((ROOT/'models').resolve()==self.root or (ROOT/'models').resolve() in self.root.parents):
            raise ArtifactCompatibilityError('Synthetic fixtures must live outside production models/')
        self.home=self.root/namespace;self.versions=self.home/'versions'

    @contextmanager
    def _writer(self):
        _safe_path(self.versions)
        lock=self.home/'.writer.lock'
        try:
            self.versions.mkdir(parents=True,exist_ok=True)
            with lock.open('x',encoding='ascii') as stream:stream.write(str(os.getpid()))
        except FileExistsError as exc:raise ArtifactPublicationError('Another writer/unfinished lock exists; no automatic lock removal') from exc
        except OSError as exc:raise ArtifactPublicationError('Cannot create artifact store/writer lock') from exc
        try:yield
        finally:
            try:lock.unlink()
            except OSError as exc:raise ArtifactPublicationError('Writer lock cleanup failed; inspect committed state before retry') from exc

    def publish(self,pipeline,*,version,family,dataset,training_frame,cutoff,source_git_commit,training_code_files,metrics,provenance):
        """Publish a supplied trusted fitted pipeline; never fit, activate or overwrite."""
        version=_slug(version)
        _validate_dataset(dataset)
        if dataset['namespace']!=self.namespace:raise ArtifactCompatibilityError('Synthetic and production dataset/artifact namespaces cannot mix')
        if family not in FAMILIES:raise ArtifactCompatibilityError('Unsupported model family')
        if not isinstance(provenance,str) or not provenance.strip():raise ArtifactTrustError('Trusted local publisher provenance required')
        if self.namespace=='production':_production_training_guard(training_frame,dataset,cutoff)
        if not isinstance(metrics,dict) or metrics.get('scope')!=('synthetic_validation' if self.namespace=='synthetic' else 'development_validation'):
            raise ArtifactSchemaError('Explicit namespace-correct metric scope required; no synthetic scores presented as ECX')
        try:
            selector=pipeline.named_steps['inputs'].func
            features=(list(MODEL_INPUT_COLUMNS) if selector is model_inputs else
                _features(selector.keywords['columns']))
        except (AttributeError,KeyError,TypeError) as exc:
            raise ArtifactCompatibilityError('Complete approved fitted pipeline required, not a standalone estimator') from exc
        summary=_pipeline_summary(pipeline,features,family)
        training=_training_summary(training_frame,cutoff)
        samples=summary['preprocessing'].get('numeric',{}).get('samples_seen',training['n'])
        if samples!=training['n']:raise ArtifactCompatibilityError('Scaler fitted sample count disagrees with training provenance')
        numeric=[c for c in features if c not in CATEGORICAL_INPUTS];cats=[c for c in features if c in CATEGORICAL_INPUTS]
        if numeric and family=='ridge':
            values=training_frame[numeric].to_numpy(dtype=float)
            state=summary['preprocessing']['numeric']
            try:
                np.testing.assert_allclose(state['mean'],values.mean(axis=0),rtol=1e-12,atol=1e-10)
                np.testing.assert_allclose(state['variance'],values.var(axis=0),rtol=1e-12,atol=1e-10)
            except AssertionError as exc:raise ArtifactCompatibilityError('Scaler statistics disagree with declared training inputs') from exc
        if cats and summary['preprocessing']['categories']['categories']!=[sorted(training_frame[c].unique().tolist()) for c in cats]:
            raise ArtifactCompatibilityError('Encoder categories disagree with declared training inputs')
        buffer=io.BytesIO()
        try:joblib.dump(pipeline,buffer,compress=3,protocol=5)
        except Exception as exc:raise ArtifactPublicationError('Trusted pipeline serialization failed') from exc
        payload=buffer.getvalue()
        if not 0<len(payload)<=MAX_PAYLOAD_BYTES:raise ArtifactPublicationError('Serialized pipeline exceeds payload size contract')
        payload_digest=_digest(payload)  # owned immutable bytes from this trusted local publisher
        restored=_deserialize(payload)
        if _pipeline_summary(restored,features,family)!=summary:raise ArtifactCompatibilityError('Serialization changed fitted preprocessing/model contract')
        probe=training_frame.iloc[:min(5,len(training_frame))]
        try:
            before=np.asarray(pipeline.predict(probe),dtype=float);after=np.asarray(restored.predict(probe),dtype=float)
            if not np.isfinite(before).all() or not np.isfinite(after).all():raise ValueError('Nonfinite parity probe')
            np.testing.assert_allclose(before,after,rtol=1e-12,atol=1e-10)
        except Exception as exc:raise ArtifactPublicationError('Trusted serialization prediction-parity probe failed') from exc
        manifest=dict(schema_version=ARTIFACT_SCHEMA_VERSION,namespace=self.namespace,version=version,
            created_at_utc=datetime.now(timezone.utc).isoformat(),model_family=family,target_type=TARGETS[family],
            dataset=dataset,input_contract=INPUT_CONTRACT,selected_features=features,pipeline=summary,training=training,
            source_git_commit=source_git_commit,code_hash_policy='UTF-8 source bytes with CRLF normalized to LF',
            code_sha256=code_hashes(),training_code_sha256=_training_code_hashes(training_code_files),
            dependencies=dependency_versions(family),metrics=metrics,
            serialization_parity=dict(probe_n=len(probe),rtol=1e-12,atol=1e-10,passed=True),
            payload=dict(filename='pipeline.joblib',format='joblib-pickle-protocol5-compressed',sha256=payload_digest,bytes=len(payload)))
        self._validate_manifest(manifest,dataset,features)
        raw=_json_bytes(manifest)
        if len(raw)>MAX_MANIFEST_BYTES:raise ArtifactPublicationError('Manifest exceeds size contract')
        approval=TrustApproval(self.namespace,version,_digest(raw),provenance)
        with self._writer():
            destination=_safe_path(self.versions/version)
            if destination.exists():raise ArtifactPublicationError('Artifact version already exists; overwrites are forbidden')
            stage=self.versions/('.staging-'+uuid.uuid4().hex)
            try:
                stage.mkdir()
                for name,data in [('pipeline.joblib',payload),('manifest.json',raw)]:
                    with (stage/name).open('xb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
                stage.rename(destination)  # same filesystem; readers only see complete named versions
            except Exception as exc:
                if stage.exists():
                    if stage.parent.resolve()!=self.versions.resolve() or not stage.name.startswith('.staging-'):
                        raise ArtifactPublicationError('Unsafe staging cleanup refused') from exc
                    shutil.rmtree(stage)
                raise ArtifactPublicationError('Publication failed; no active version changed') from exc
        return approval

    def _validate_manifest(self,manifest,dataset,features):
        try:Draft202012Validator(MANIFEST_SCHEMA).validate(manifest)
        except Exception as exc:raise ArtifactSchemaError('Artifact manifest does not match versioned schema') from exc
        _validate_dataset(manifest['dataset'])
        if manifest['namespace']!=self.namespace or manifest['dataset']!=dataset or dataset['namespace']!=self.namespace:
            raise ArtifactCompatibilityError('Dataset provenance/namespace mismatch')
        if manifest['selected_features']!=list(validate_columns(features)) or manifest['target_type']!=TARGETS[manifest['model_family']]:
            raise ArtifactCompatibilityError('Feature order or direct-price/ratio target mismatch')
        if manifest['dependencies']!=dependency_versions(manifest['model_family']):raise ArtifactCompatibilityError('Exact dependency/Python ABI versions do not match')
        if manifest['code_sha256']!=code_hashes():raise ArtifactCompatibilityError('Pipeline source/feature preparation/lock hashes do not match')
        for name,digest in manifest['training_code_sha256'].items():
            path=Path(name)
            if path.is_absolute() or '..' in path.parts or path.suffix!='.py' or path.as_posix()!=name or not re.fullmatch('[a-f0-9]{64}',digest):
                raise ArtifactSchemaError('Invalid training-driver provenance hashes')
        _validate_pipeline_metadata(manifest)
        try:
            created=datetime.fromisoformat(manifest['created_at_utc'])
            if created.tzinfo is None or created.utcoffset().total_seconds()!=0:raise ValueError('UTC timestamp required')
            training=manifest['training'];start,end=map(pd.Timestamp,training['feature_date_range'])
            label_start,label_end=map(pd.Timestamp,training['target_date_range']);boundary=pd.Timestamp(training['cutoff'])
            if not start<=end<boundary<=pd.Timestamp('2025-01-01') or not label_start<=label_end<boundary:
                raise ValueError('Invalid training cutoffs')
            if not label_start>start or not label_end>end:raise ValueError('Invalid target range')
            if manifest['metrics'].get('scope')!=('synthetic_validation' if self.namespace=='synthetic' else 'development_validation'):
                raise ValueError('Invalid metrics scope')
        except Exception as exc:raise ArtifactCompatibilityError('Invalid training provenance or metric namespace') from exc

    def load(self,version,*,trust=None,dataset,features=MODEL_INPUT_COLUMNS):
        """Fail closed. Manifest provenance approval is independent of payload checksums."""
        version=_slug(version);features=_features(features);_validate_dataset(dataset)
        if not isinstance(trust,TrustApproval):raise ArtifactTrustError('Independently trusted provenance approval required before deserialization')
        trust.validate(self.namespace,version)
        folder=_safe_path(self.versions/version)
        raw=_read_bounded(folder/'manifest.json',MAX_MANIFEST_BYTES)
        if not hmac.compare_digest(_digest(raw),trust.manifest_sha256):raise ArtifactIntegrityError('Manifest differs from independently trusted fingerprint')
        manifest=_parse_json(raw)
        self._validate_manifest(manifest,dataset,features)
        if manifest['version']!=version:raise ArtifactCompatibilityError('Manifest version does not match immutable directory')
        payload=_read_bounded(folder/'pipeline.joblib',MAX_PAYLOAD_BYTES)
        spec=manifest['payload']
        if len(payload)!=spec['bytes'] or not hmac.compare_digest(_digest(payload),spec['sha256']):
            raise ArtifactIntegrityError('Pipeline bytes fail size/checksum verification')
        # Deserialize the SAME verified bytes, not a pathname that could be swapped.
        pipeline=_deserialize(payload)
        if _pipeline_summary(pipeline,list(features),manifest['model_family'])!=manifest['pipeline']:
            raise ArtifactCompatibilityError('Fitted pipeline/preprocessor state differs from manifest')
        return LoadedArtifact(manifest,pipeline)

    def _pointer(self):
        path=_safe_path(self.home/'active.json')
        if not path.exists():return None
        value=_parse_json(_read_bounded(path,MAX_MANIFEST_BYTES))
        try:
            if set(value)!={'schema_version','namespace','current','previous'} or value['schema_version']!=POINTER_SCHEMA_VERSION or value['namespace']!=self.namespace:
                raise ValueError('Invalid pointer')
            for item in [value['current'],value['previous']]:
                if item is not None:
                    if set(item)!={'version','manifest_sha256'} or not re.fullmatch('[a-f0-9]{64}',item['manifest_sha256']):raise ValueError('Invalid pointer pin')
                    _slug(item['version'])
            if value['current'] is None:raise ValueError('Missing current')
        except (ValueError,TypeError) as exc:raise ArtifactSchemaError('Invalid active-version pointer') from exc
        return value

    def _switch(self,version,trust,dataset,features,expected_active,rollback=False):
        with self._writer():
            old=self._pointer();current=None if old is None else old['current']['version']
            if current!=expected_active:raise ArtifactPublicationError('Active version changed; compare-and-swap failed')
            if rollback:
                if old is None or old['previous'] is None:raise ArtifactPublicationError('No previous version to roll back to')
                version=old['previous']['version']
            if version==current:raise ArtifactPublicationError('Requested version is already active')
            loaded=self.load(version,trust=trust,dataset=dataset,features=features)
            if rollback and old['previous']['manifest_sha256']!=trust.manifest_sha256:
                raise ArtifactIntegrityError('Rollback pointer differs from independent trust approval')
            pointer=dict(schema_version=POINTER_SCHEMA_VERSION,namespace=self.namespace,
                current=dict(version=version,manifest_sha256=trust.manifest_sha256),previous=None if old is None else old['current'])
            temp=self.home/('.active-'+uuid.uuid4().hex+'.tmp')
            try:
                with temp.open('xb') as stream:stream.write(_json_bytes(pointer));stream.flush();os.fsync(stream.fileno())
                os.replace(temp,self.home/'active.json')
            except Exception as exc:raise ArtifactPublicationError('Atomic activation failed; previous pointer retained') from exc
            finally:
                if temp.exists():temp.unlink()
            return loaded

    def activate(self,version,*,trust,dataset,expected_active=None,features=MODEL_INPUT_COLUMNS):
        return self._switch(_slug(version),trust,dataset,features,expected_active)

    def rollback(self,*,trust,dataset,expected_active,features=MODEL_INPUT_COLUMNS):
        return self._switch(None,trust,dataset,features,expected_active,rollback=True)

    def load_active(self,*,trust=None,dataset,features=MODEL_INPUT_COLUMNS):
        pointer=self._pointer()
        if pointer is None:raise ArtifactNotFoundError('No active trusted artifact; no legacy fallback')
        if not isinstance(trust,TrustApproval) or pointer['current']['manifest_sha256']!=trust.manifest_sha256:
            raise ArtifactTrustError('Active pointer is not a source of authenticity; independent approval required')
        return self.load(pointer['current']['version'],trust=trust,dataset=dataset,features=features)
