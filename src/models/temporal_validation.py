"""M02 development-only folds and unfitted model/preprocessing factories.

No search, fitting, performance selection or artifact writes occur on import
or in dataset/fold preparation. Real model fitting requires a later approved run.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

from src.dataset_pipeline import ROOT, SCHEMA_VERSION, load_versioned_dataset, sha
from src.models.temporal_split import DEFAULT_CUTOFF, temporal_split
from src.target_preparation import CATEGORICAL_INPUTS, MODEL_INPUT_COLUMNS, select_model_inputs

from src.paths import PATHS
DEFAULT_DATASET = PATHS.approved_dataset
APPROVED_DATASET_ID = '728878db0b6498fdf17c96945c9fd6f8beb62bd65a909831e2debd1222f23bf3'
APPROVED_MANIFEST_SHA256 = '1c7751ddb828bab33b0cbce86554fdb8c905195a213c10701697395d1eaa8e2f'
NUMERIC_INPUTS = tuple(c for c in MODEL_INPUT_COLUMNS if c not in CATEGORICAL_INPUTS)
DEFAULT_WINDOWS = (('2022-01-01','2022-12-31'), ('2023-01-01','2023-12-31'),
                   ('2024-01-01','2024-12-31'))
SEED = 42


def load_validation_dataset(folder=DEFAULT_DATASET):
    """Require exact approved D06 schema/manifest and verify every payload hash."""
    folder = Path(folder)
    if not folder.is_dir() or not (folder/'manifest.json').is_file():
        raise ValueError('M02 requires a manifest-backed D06 version directory; legacy CSV inputs are incompatible')
    if sha(folder/'manifest.json') != APPROVED_MANIFEST_SHA256:
        raise ValueError('D06 manifest hash is not the approved snapshot')
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    if (manifest['schema_version'] != SCHEMA_VERSION or manifest['dataset_id'] != APPROVED_DATASET_ID
            or manifest['model_input_allowlist'] != list(MODEL_INPUT_COLUMNS)
            or manifest['training_testing_cutoff'] != DEFAULT_CUTOFF):
        raise ValueError('Incompatible dataset schema, allowlist, identity or cutoff')
    if manifest['instrument_identity'] != ['symbol','warehouse','production_year']:
        raise ValueError('Incompatible instrument identity')
    checked = {}
    for artifact in manifest['artifacts'].values():
        checked.update(artifact['files'])
    checked.update(manifest['auxiliary_files'])
    for filename, digest in checked.items():
        if Path(filename).name != filename or sha(folder/filename) != digest:
            raise ValueError(f'D06 file hash mismatch: {filename}')
    frame = load_versioned_dataset(folder, 'targets')
    final = temporal_split(frame, cutoff=DEFAULT_CUTOFF)
    expected_train = load_versioned_dataset(folder, 'train').observation_id.tolist()
    expected_test = load_versioned_dataset(folder, 'test').observation_id.tolist()
    if final.train.observation_id.tolist() != expected_train or final.test.observation_id.tolist() != expected_test:
        raise ValueError('Approved split membership disagrees with D06 exports')
    return frame, manifest, checked


def model_inputs(frame):
    """Stateless allowlist and finite-input validation; no learned filling."""
    selected = select_model_inputs(frame)
    if not np.isfinite(selected[list(NUMERIC_INPUTS)].to_numpy(dtype=float)).all():
        raise ValueError('Eligible finite numeric inputs required; no learned imputation in M02')
    # Fixed representation conversion only. Mixed bool/float passthrough would
    # otherwise make a NumPy object matrix for tree estimators, despite values
    # being numeric. No statistics or feature meanings are learned here.
    selected[list(NUMERIC_INPUTS)] = selected[list(NUMERIC_INPUTS)].astype(float)
    if selected[list(CATEGORICAL_INPUTS)].isna().any().any():
        raise ValueError('Missing categorical inputs are not silently imputed')
    return selected


def input_names_out(transformer, input_features):
    return np.array(MODEL_INPUT_COLUMNS, dtype=object)


def make_model_pipeline(kind, parameters=None):
    """Fresh unfitted Pipeline per candidate/fold/final fit; never share state.

    Ridge scales only numeric inputs; one-hot indicators remain binary. Trees
    get raw numeric inputs. Encoder categories are learned on train only, with
    unseen validation/test categories ignored. No feature selection/imputation.
    """
    parameters = {} if parameters is None else dict(parameters)
    if kind == 'ridge':
        estimator = Ridge(**{'alpha': 1., **parameters})
        numeric = StandardScaler()
    elif kind == 'random_forest':
        estimator = RandomForestRegressor(**{'n_estimators':100, 'max_depth':6,
            **parameters, 'random_state':SEED, 'n_jobs':1})
        numeric = 'passthrough'
    elif kind == 'xgboost':
        from xgboost import XGBRegressor
        estimator = XGBRegressor(**{'n_estimators':120,'max_depth':3,'learning_rate':.05,
            'subsample':.85,'colsample_bytree':.85, **parameters, 'random_state':SEED, 'n_jobs':1})
        numeric = 'passthrough'
    else:
        raise ValueError('Unknown candidate family')
    preprocess = ColumnTransformer([
        ('numeric', numeric, list(NUMERIC_INPUTS)),
        ('categories', OneHotEncoder(handle_unknown='ignore', sparse_output=False), list(CATEGORICAL_INPUTS))
    ], remainder='drop', sparse_threshold=0)
    return Pipeline([
        ('inputs', FunctionTransformer(model_inputs, feature_names_out=input_names_out)),
        ('preprocess', preprocess), ('model', estimator)])


def reconstructed_prices(kind, predictions, current_prices):
    """Preserve Ridge direct-price / tree ratio outcomes; no horizon change."""
    from src.models.price_reconstruction import MODEL_TARGETS,reconstruct_prices
    if kind not in MODEL_TARGETS:raise ValueError('Unknown model target contract')
    return reconstruct_prices(predictions,current_prices,MODEL_TARGETS[kind])


def bounded_search_plan():
    candidates = []
    for alpha in [.1, 1., 10.]:
        candidates.append(dict(kind='ridge', parameters=dict(alpha=alpha), target='target_price_t_plus_1'))
    for depth in [6, 12]:
        candidates.append(dict(kind='random_forest', parameters=dict(n_estimators=100,max_depth=depth), target='target_price_ratio'))
    for depth in [3,5]:
        for rate in [.05,.1]:
            candidates.append(dict(kind='xgboost',parameters=dict(n_estimators=120,max_depth=depth,learning_rate=rate,
                subsample=.85,colsample_bytree=.85),target='target_price_ratio'))
    for i, candidate in enumerate(candidates, 1):
        candidate['candidate_id'] = f'C{i:02d}'
    return dict(candidates=candidates, temporal_folds=3, validation_model_fits=27,
        planned_final_model_fits=3, maximum_total_model_fits=30, random_seed=SEED,
        selection_metric='Unweighted mean of three fold RMSEs in reconstructed ETB/feresula prices; lower is better',
        tie_policy='Within absolute 1e-9 ETB of best mean RMSE: lower configuration order within family; no holdout tie-break',
        selection_scope='Select configuration within each required model family; no family removal or blend tuning',
        execution='NOT RUN: owner approval required for real-data searches/final fitting',
        cpu_policy='Sequential candidates and folds; estimator n_jobs=1; no nested parallelism',
        memory_policy='Dense fold-local encoding; retain one fit at a time; no ensemble of all search fits in memory',
        blend=dict(ridge=.5,random_forest=.25,xgboost=.25,extra_model_fits=0,tuned=False),
        heldout_policy='2025+ is inspected retrospective evaluation, not pristine independent prospective validation')


def load_training_split(folder=DEFAULT_DATASET):
    frame, _, _ = load_validation_dataset(folder)
    return temporal_split(frame, cutoff=DEFAULT_CUTOFF)


def production_fit_disabled():
    raise RuntimeError('M02 prepares temporal folds and unfitted pipelines only. Real searches/final training '
                       'and legacy artifact writes are disabled pending an approved M06 executor. '
                       'Use reports/validation/M02/validate_validation.py for the no-fit audit.')


def select_configurations(records):
    """Pure, bounded selection from complete development-fold scores only.

    No fitting or score computation occurs here. Missing scores cannot silently
    select defaults. Synthetic regression scores test the policy, not accuracy.
    """
    plan = bounded_search_plan()
    expected = {(c['candidate_id'], f'F{i:02d}') for c in plan['candidates'] for i in range(1,4)}
    supplied = set()
    values = {}
    for row in records:
        key = (row['candidate_id'], row['fold_id'])
        if key not in expected or key in supplied:
            raise ValueError('Unknown/duplicate candidate-fold score')
        endpoint = DEFAULT_WINDOWS[int(row['fold_id'][1:])-1][1]
        if row['partition'] != 'validation' or row['validation_endpoint'] != endpoint:
            raise ValueError('Only declared development validation scores may select parameters')
        value = float(row['rmse_price'])
        if not np.isfinite(value) or value < 0:
            raise ValueError('Finite nonnegative validation RMSE required')
        supplied.add(key); values[key] = value
    if supplied != expected:
        raise ValueError('Complete scores for all 27 declared candidate-fold combinations required')
    output = {}
    for family in ['ridge','random_forest','xgboost']:
        candidates = [c for c in plan['candidates'] if c['kind'] == family]
        means = {c['candidate_id']: float(np.mean([values[c['candidate_id'],f'F{i:02d}'] for i in range(1,4)])) for c in candidates}
        best = min(means.values())
        selected = next(c for c in candidates if abs(means[c['candidate_id']] - best) <= 1e-9)
        output[family] = dict(candidate_id=selected['candidate_id'], mean_validation_rmse_price=means[selected['candidate_id']])
    return output


@dataclass
class ValidationFold:
    fold_id: str
    cutoff: str
    endpoint: str
    audit: pd.DataFrame
    coverage: str

    @property
    def train(self):
        return self.audit[self.audit.fold_partition.eq('train')].copy()

    @property
    def validation(self):
        return self.audit[self.audit.fold_partition.eq('validation')].copy()


def make_temporal_folds(frame, windows=DEFAULT_WINDOWS, *, holdout=DEFAULT_CUTOFF,
                        min_train_rows=100, min_validation_rows=100, min_instruments=2, strict=True):
    """Expand training from the archive start; preserve every excluded row.

    The minimums are engineering coverage diagnostics, not significance or
    accuracy guarantees. No fold is silently skipped or optimized on holdout.
    """
    origin = pd.Timestamp(holdout)
    if origin != pd.Timestamp(DEFAULT_CUTOFF):
        raise ValueError('The approved holdout cutoff must not be moved')
    if not windows:
        raise ValueError('At least one temporal validation window required')
    if min(min_train_rows, min_validation_rows, min_instruments) < 1:
        raise ValueError('Positive minimum coverage thresholds required')
    boundaries = []
    previous_end = None
    for start, end in windows:
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        if (pd.isna(a) or pd.isna(b) or a.tz is not None or b.tz is not None
                or a != a.normalize() or b != b.normalize()
                or a > b or b >= origin or (previous_end is not None and a <= previous_end)):
            raise ValueError('Validation windows must be ordered, disjoint dates entirely before holdout')
        boundaries.append((a,b)); previous_end = b
    folds = []
    for i, (start, end) in enumerate(boundaries, 1):
        split = temporal_split(frame, cutoff=start, evaluation_end=end)
        audit = split.audit
        audit['fold_partition'] = audit.split_partition.replace({'test':'validation'})
        audit['fold_exclusion_reasons'] = audit.split_exclusion_reasons
        held = audit.feature_observation_date.ge(origin)
        audit.loc[held, 'fold_exclusion_reasons'] += ';heldout_period'
        audit['fold_exclusion_reasons'] = audit.fold_exclusion_reasons.str.strip(';')
        train, val = split.train, split.test
        coverage = ('sufficient' if len(train) >= min_train_rows and len(val) >= min_validation_rows
            and train.instrument_id.nunique() >= min_instruments and val.instrument_id.nunique() >= min_instruments
            else 'insufficient')
        if coverage == 'insufficient' and strict:
            raise ValueError(f'Insufficient history/coverage for fold {i}: train={len(train)}, validation={len(val)}, '
                f'instruments={train.instrument_id.nunique()}/{val.instrument_id.nunique()}')
        assert train.feature_observation_date.lt(start).all() and train.target_observation_date.lt(start).all()
        assert val.feature_observation_date.ge(start).all() and val.target_observation_date.le(end).all()
        assert not set(train.observation_id) & set(val.observation_id)
        folds.append(ValidationFold(f'F{i:02d}', str(start.date()),str(end.date()),audit,coverage))
    return folds
