"""M06 explicitly authorized, sequential experiments and inactive candidates.

One fresh worker per attempted estimator fit bounds retained memory and permits
resource-triggered termination. An fsynced hash-chained ledger counts attempts
before launch, including failures. No retries, activation or serving defaults.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import hashlib
from importlib.metadata import version as package_version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from src.paths import PROJECT_ROOT as ROOT, PATHS
from src.dataset_pipeline import read_export, schema_for, NULL_TOKEN, load_versioned_dataset
from src.target_preparation import MODEL_INPUT_COLUMNS, select_model_inputs
from src.models.temporal_split import temporal_split, DEFAULT_CUTOFF
from src.models.temporal_validation import (bounded_search_plan, make_temporal_folds, make_model_pipeline,
    load_validation_dataset, DEFAULT_WINDOWS, model_inputs, select_configurations)
from src.models.feature_diagnostics import (ablation_experiment_plan, ablation_configurations,
    make_ablation_pipeline, select_ablation_inputs)
from src.models.evaluation import evaluate_predictions, persistence_predictions, summarize_evaluation
from src.models.model_diagnostics import (baseline_relative_metrics, training_majority_direction,
    majority_validation_score, diagnostic_report, fitted_feature_effects)
from src.models.price_reconstruction import reconstruct_prices, MODEL_TARGETS, fixed_blend_prices
from src.models.artifacts import ArtifactStore, d06_dataset_contract, code_hashes
from src.models.inference import InferenceService, request_from_observation
from src.contracts import ArtifactReference, DatasetReference
from src.models.training_resources import ResourceLimits, WindowsResources

EVIDENCE = ROOT / 'reports/validation/M06'
TRAINING_FILES = ['src/models/controlled_training.py', 'src/models/training_resources.py']
AUTHORIZED_ATTEMPTS = 51
BASELINE_COMMIT = '94c1d0b'
ATTRIBUTE_SUFFIX = (b'\n# M06 immutable experiment evidence uses exact payload hashes.\n'
    b'/reports/validation/M06/runs/** -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol\n')


def utc():
    return datetime.now(timezone.utc).isoformat()


def plain(value):
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError('Nonfinite experiment evidence cannot be serialized')
    return value


def canonical(value):
    return json.dumps(plain(value), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def parameter_state(value):
    """Record approved constructor metadata, including XGB's NaN missing marker.

    This is never used for numerical predictions/metrics, which must stay finite.
    """
    if isinstance(value, type):
        return value.__module__ + '.' + value.__qualname__
    if isinstance(value, np.generic):
        return parameter_state(value.item())
    if isinstance(value, dict):
        return {k: parameter_state(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [parameter_state(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return {'nonfinite_constructor_parameter': str(value)}
    return value


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    """Exclusive evidence writes: completed files are never silently replaced."""
    path = Path(path)
    data = json.dumps(plain(value), indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


class FitBudget:
    """Append-only cumulative accounting for this one owner authorization."""
    def __init__(self, path, authorization_sha256, maximum=AUTHORIZED_ATTEMPTS):
        self.path = Path(path)
        self.authorization = authorization_sha256
        self.maximum = maximum
        self.events = []
        if self.path.exists():
            for line in self.path.read_text(encoding='utf-8').splitlines():
                item = json.loads(line)
                checksum = item.pop('sha256')
                if (hashlib.sha256(canonical(item)).hexdigest() != checksum or
                    item['sequence'] != len(self.events) + 1 or
                    item['previous_sha256'] != (self.events[-1]['sha256'] if self.events else '0' * 64) or
                    item['authorization_sha256'] != self.authorization):
                    raise ValueError('Invalid or mismatched fit-budget ledger; no fitting permitted')
                item['sha256'] = checksum
                self.events.append(item)
        if self.attempted > maximum:
            raise ValueError('Authorized fit budget already exceeded; no fitting permitted')

    @property
    def attempted(self):
        return sum(e['event'] == 'attempt' for e in self.events)

    def append(self, event, **fields):
        item = dict(sequence=len(self.events) + 1, previous_sha256=self.events[-1]['sha256'] if self.events else '0' * 64,
            authorization_sha256=self.authorization, at_utc=utc(), event=event, **fields)
        item['sha256'] = hashlib.sha256(canonical(item)).hexdigest()
        with self.path.open('a', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(item, sort_keys=True, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        self.events.append(item)

    def begin(self, task):
        if self.attempted >= self.maximum:
            raise RuntimeError('No authorized estimator-fit attempts remain')
        if any(e['event'] == 'attempt' and e['task'] == task for e in self.events):
            raise RuntimeError('Attempted task cannot be automatically retried')
        number = self.attempted + 1
        self.append('attempt', task=task, attempt=number, remaining=self.maximum - number)
        return number

    def finish(self, task, attempt, status, **fields):
        if status not in ['completed', 'failed', 'resource_stopped']:
            raise ValueError('Unknown fit outcome')
        if not any(e['event'] == 'attempt' and e['task'] == task and e['attempt'] == attempt for e in self.events):
            raise ValueError('Outcome has no recorded attempt')
        if any(e['event'] == 'outcome' and e['attempt'] == attempt for e in self.events):
            raise ValueError('Attempt already has an outcome')
        self.append('outcome', task=task, attempt=attempt, status=status, **plain(fields))

    def summary(self):
        outcomes = [e for e in self.events if e['event'] == 'outcome']
        return dict(authorized=self.maximum, attempted=self.attempted,
            completed=sum(e['status'] == 'completed' for e in outcomes),
            failed=sum(e['status'] == 'failed' for e in outcomes),
            resource_stopped=sum(e['status'] == 'resource_stopped' for e in outcomes),
            unresolved=self.attempted - len(outcomes), retries=0, remaining=self.maximum - self.attempted)


def membership(frame):
    return hashlib.sha256('\n'.join(sorted(frame.observation_id)).encode()).hexdigest()


def table(path, frame):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    frame.to_csv(path, index=False, na_rep=NULL_TOKEN, float_format='%.17g', date_format='%Y-%m-%d')
    schema = schema_for(frame)
    pd.testing.assert_frame_equal(frame.reset_index(drop=True), read_export(path, schema), check_exact=True)
    record = dict(file=path.name, sha256=digest(path), schema=schema, rows=len(frame))
    save(path.with_suffix('.schema.json'), record)
    return record


def load_table(path):
    path = Path(path)
    spec = read(path.with_suffix('.schema.json'))
    if digest(path) != spec['sha256']:
        raise ValueError(f'Experiment input hash mismatch: {path.name}')
    frame = read_export(path, spec['schema'])
    if len(frame) != spec['rows']:
        raise ValueError('Experiment input row-count mismatch')
    return frame


def verify_protected(baseline):
    for key in ['protected_sha256', 'original_source_sha256']:
        for name, expected in baseline[key].items():
            if digest(ROOT / name) != expected:
                if key == 'protected_sha256' and name == '.gitattributes':
                    current = (ROOT / name).read_bytes()
                    if current.endswith(ATTRIBUTE_SUFFIX) and hashlib.sha256(current[:-len(ATTRIBUTE_SUFFIX)]).hexdigest() == expected:
                        continue  # All original rules preserved; one scoped checksum rule appended.
                raise ValueError(f'Protected file changed: {name}')


def preflight():
    baseline = read(EVIDENCE / 'baseline.json')
    if not baseline['initial_worktree_clean'] or not baseline['source_git_commit'].startswith(BASELINE_COMMIT):
        raise ValueError('Missing clean approved checkpoint evidence')
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() != baseline['source_git_commit']:
        raise ValueError('Training must start from the verified checkpoint recorded in the baseline')
    tasks = (ROOT / 'TASKS.md').read_text(encoding='utf-8')
    for task in ['M02', 'M03', 'M04', 'M05', 'Q02']:
        section = tasks.split('### ' + task + ' — ', 1)[1].split('\n### ', 1)[0]
        if 'Status: **Completed**' not in section:
            raise ValueError(f'Incomplete M06 prerequisite: {task}')
    verify_protected(baseline)
    contract = d06_dataset_contract()
    plan, ablation = bounded_search_plan(), ablation_experiment_plan()
    if plan != read(ROOT / 'reports/validation/M02/search_plan.json') or ablation != read(ROOT / 'reports/validation/M04/ablation_plan.json'):
        raise ValueError('Approved experimental protocol changed')
    q02 = read(ROOT / 'reports/validation/Q02/completion.json')
    if q02['status'] != 'Completed' or q02['full_suite']['passed'] != 502 or not q02['integrity']['all_unchanged']:
        raise ValueError('Q02 prerequisites not verified')
    for name, expected in read(ROOT / 'reports/validation/Q02/validation.json')['current_source_sha256'].items():
        if digest(ROOT / name) != expected:
            raise ValueError('Q02 tested source changed')
    resources = WindowsResources(ROOT).sample()
    ResourceLimits().before(resources)
    return dict(at_utc=utc(), source_git_commit=baseline['source_git_commit'], initial_worktree_clean=True,
        protected_count=len(baseline['protected_sha256']), original_source_count=len(baseline['original_source_sha256']),
        protected_policy='All originals byte-identical except .gitattributes: exact original prefix plus one M06-run raw-byte rule',
        dataset=contract, model_inputs=list(MODEL_INPUT_COLUMNS), protocol=plan, ablations=ablation,
        dependencies=dict(python=platform.python_version(), **{p: package_version(p) for p in
            ['numpy', 'pandas', 'scikit-learn', 'xgboost', 'joblib', 'scipy', 'threadpoolctl']}),
        pipeline_code_sha256=code_hashes(), training_driver_sha256={name: hashlib.sha256((ROOT / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() for name in TRAINING_FILES},
        resource_limits=ResourceLimits().record(), resources=resources,
        verified_dependencies=['M02', 'M03', 'M04', 'M05', 'Q02'],
        previous_framework_gate='D06/M01/M02/M03/M04/M05/P01/B01/P02/Q02 verified; real empirical work authorized now',
        source_assumptions='Observation-date after-close/all-records-received; actual receipt times and authoritative source units/rights unverified')


def prepare_development(run):
    frame, manifest, checked = load_validation_dataset()
    if len(checked) != 27 or len(frame) != 14565 or manifest['model_input_allowlist'] != list(MODEL_INPUT_COLUMNS):
        raise ValueError('Unexpected approved dataset')
    source = run / 'partitions'
    source.mkdir()
    expected = read(ROOT / 'reports/validation/M02/folds.json')
    info = []
    for index, window in enumerate(DEFAULT_WINDOWS):
        fold = make_temporal_folds(frame, windows=[window])[0]
        key = f'F{index + 1:02d}'
        train, validation = fold.train, fold.validation
        old = expected[index]
        if (len(train) != old['train_count'] or len(validation) != old['validation_count'] or
            membership(train) != old['train_membership_sha256'] or membership(validation) != old['validation_membership_sha256']):
            raise ValueError('Approved fold membership differs')
        folder = source / key
        folder.mkdir()
        table(folder / 'train.csv', train)
        table(folder / 'validation.csv', validation)
        columns = ['observation_id', 'instrument_id', 'feature_observation_date', 'target_observation_date',
            'fold_partition', 'fold_exclusion_reasons']
        table(folder / 'population_audit.csv', fold.audit[columns])
        save(folder / 'membership.json', old)
        info.append(dict(fold_id=key, cutoff=window[0], endpoint=window[1], train_n=len(train), validation_n=len(validation)))
        del fold, train, validation
        gc.collect()
    save(run / 'development_partitions.json', info)
    del frame
    gc.collect()
    return info


def fit_signature(pipeline, train, validation, family, columns):
    def values(frame):
        selected = select_ablation_inputs(frame, columns=list(columns))
        payload = selected.to_csv(index=False, float_format='%.17g').encode()
        return hashlib.sha256(payload).hexdigest()
    processor = pipeline.named_steps['preprocess']
    structure = [(name, type(transform).__name__, transform.get_params() if hasattr(transform, 'get_params') else transform, list(cols))
        for name, transform, cols in processor.transformers]
    target = train.target_price_t_plus_1 if family == 'ridge' else train.target_price_ratio
    return dict(family=family, features=list(columns), estimator_parameters=parameter_state(pipeline.named_steps['model'].get_params()),
        preprocessing=parameter_state(structure), training_membership=membership(train),
        ordered_training_ids=hashlib.sha256('\n'.join(train.observation_id).encode()).hexdigest(),
        ordered_validation_ids=hashlib.sha256('\n'.join(validation.observation_id).encode()).hexdigest(),
        training_values=values(train), validation_values=values(validation),
        target_values=hashlib.sha256(target.to_numpy(dtype=np.float64).tobytes()).hexdigest())


def prediction_evidence(pipeline, family, frame, train_instruments, output):
    raw = np.asarray(pipeline.predict(frame), dtype=float)
    prices = reconstruct_prices(raw, frame.closing_price_birr.to_numpy(dtype=float), MODEL_TARGETS[family])
    predictions = pd.DataFrame(dict(observation_id=frame.observation_id.to_numpy(),
        instrument_id=frame.instrument_id.to_numpy(), feature_observation_date=frame.feature_observation_date.to_numpy(), prediction=prices))
    audit, metrics = evaluate_predictions(frame, predictions, training_instruments=train_instruments)
    base_audit, baseline = evaluate_predictions(frame, persistence_predictions(frame), training_instruments=train_instruments)
    if metrics['n'] != len(frame):
        raise ValueError('Eligible experiment population changed')
    raw_by_id = pd.Series(raw, index=frame.observation_id)
    audit['raw_model_output'] = audit.observation_id.map(raw_by_id)
    audit['predicted_change'] = audit.prediction - audit.closing_price_birr
    audit['predicted_return_decimal'] = audit.predicted_change / audit.closing_price_birr
    audit['predicted_price_per_kg'] = audit.prediction / 17
    columns = ['observation_id', 'instrument_id', 'symbol', 'warehouse', 'production_year',
        'feature_observation_date', 'target_observation_date', 'target_horizon_calendar_days',
        'closing_price_birr', 'target_price_t_plus_1', 'raw_model_output', 'prediction', 'predicted_change',
        'predicted_return_decimal', 'predicted_price_per_kg', 'evaluated', 'evaluation_exclusion_reasons',
        'actual_direction', 'predicted_direction', 'seen_in_training']
    columns += [c for c in frame if c.startswith('source_') and c not in columns]
    table(output, audit[columns])
    return audit[columns], dict(metrics=metrics, persistence=baseline,
        persistence_relative=baseline_relative_metrics(audit, base_audit)), raw, prices


def worker(spec_path):
    spec_path = Path(spec_path).resolve()
    if not spec_path.is_relative_to(EVIDENCE.resolve()) or spec_path.name != 'spec.json':
        raise ValueError('Worker spec must belong to this M06 evidence directory')
    spec = read(spec_path)
    run = Path(spec['run'])
    ledger = FitBudget(EVIDENCE / 'fit_budget.jsonl', spec['authorization_sha256'])
    if not any(e['event'] == 'attempt' and e['task'] == spec['task'] and e['attempt'] == spec['attempt'] for e in ledger.events):
        raise ValueError('No recorded authorization for this worker attempt')
    if any(e['event'] == 'outcome' and e['attempt'] == spec['attempt'] for e in ledger.events):
        raise ValueError('Completed worker attempt cannot run again')
    if read(run / 'protocol.json')['training_driver_sha256'] != {name: hashlib.sha256((ROOT / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() for name in TRAINING_FILES}:
        raise ValueError('Frozen training implementation changed')
    train, validation = load_table(spec['train_path']), load_table(spec['validation_path'])
    if spec['stage'] == 'final':
        if digest(run / 'frozen_selection.json') != spec['selection_sha256']:
            raise ValueError('Final selection is not frozen')
        if len(train) != 6161 or len(validation) != 2371:
            raise ValueError('Final evaluation population changed')
    if not train.feature_observation_date.lt(spec['cutoff']).all() or not train.target_observation_date.lt(spec['cutoff']).all():
        raise ValueError('Training features/targets cross cutoff')
    if set(train.observation_id) & set(validation.observation_id):
        raise ValueError('Training/validation overlap')
    if not validation.feature_observation_date.ge(spec['cutoff']).all() or (spec.get('endpoint') and not validation.target_observation_date.le(spec['endpoint']).all()):
        raise ValueError('Evaluation date boundary changed')
    pipeline = (make_ablation_pipeline('ridge', spec['features'], {'alpha': 1.}) if spec['stage'] == 'ablation'
        else make_model_pipeline(spec['family'], spec['parameters']))
    signature = fit_signature(pipeline, train, validation, spec['family'], spec['features'])
    output = spec_path.parent / 'outputs'
    output.mkdir()
    save(output / 'fit_entered.json', dict(at_utc=utc(), attempt=spec['attempt'], signature=signature))
    started = time.perf_counter()
    target = train.target_price_t_plus_1 if spec['family'] == 'ridge' else train.target_price_ratio
    pipeline.fit(train, target)
    fit_seconds = time.perf_counter() - started
    save(output / 'fit_completed.json', dict(at_utc=utc(), fit_seconds=fit_seconds))
    train_ids = set(train.instrument_id)
    train_audit, training, _, _ = prediction_evidence(pipeline, spec['family'], train, train_ids, output / 'training_predictions.csv')
    validation_audit, evaluation, raw, prices = prediction_evidence(pipeline, spec['family'], validation, train_ids, output / 'evaluation_predictions.csv')
    majority = training_majority_direction(train, spec['cutoff'])
    evaluation['training_majority_reference'] = majority
    evaluation['majority_direction_score'] = majority_validation_score(majority, validation_audit)
    edges = np.unique(np.quantile(train.closing_price_birr.to_numpy(), [.25, .5, .75])).tolist()
    save(output / 'diagnostics.json', diagnostic_report(validation_audit, price_edges=edges))
    effects = fitted_feature_effects(pipeline, spec['family'])
    save(output / 'feature_effects.json', effects)
    table(output / 'feature_effects.csv', pd.DataFrame(effects['features']))
    complexity = dict(input_feature_count=len(spec['features']),
        encoded_feature_count=len(pipeline.named_steps['preprocess'].get_feature_names_out()),
        estimator_parameters=parameter_state(pipeline.named_steps['model'].get_params()))
    if spec['family'] == 'random_forest':
        complexity.update(total_nodes=sum(tree.tree_.node_count for tree in pipeline.named_steps['model'].estimators_),
            fitted_trees=len(pipeline.named_steps['model'].estimators_))
    publication = None
    if spec['stage'] == 'final':
        contract = read(run / 'protocol.json')['dataset']
        store = ArtifactStore(ROOT / 'models/artifacts' / run.name, 'production')
        version = spec['family'] + '-' + run.name
        trust = store.publish(pipeline, version=version, family=spec['family'], dataset=contract,
            training_frame=train, cutoff=DEFAULT_CUTOFF, source_git_commit=spec['source_git_commit'],
            training_code_files=TRAINING_FILES,
            metrics=plain(dict(scope='development_validation', candidate_release_status='candidate_only_not_activated',
                selected_configuration=spec['candidate_id'], selection_sha256=spec['selection_sha256'],
                development_validation=read(run / 'frozen_selection.json')['selected'][spec['family']],
                training=training, retrospective_evaluation=evaluation,
                evaluation_ranges=dict(feature=[str(validation.feature_observation_date.min().date()), str(validation.feature_observation_date.max().date())],
                    target=[str(validation.target_observation_date.min().date()), str(validation.target_observation_date.max().date())]),
                limitations=['Retrospective previously inspected test period', 'Unverified receipt timing/source units/rights',
                    'Not evidence of trading profitability or causal feature effects', 'Raw-vs-ratio target effects not independently isolated'])),
            provenance='Owner-authorized M06 controlled local ECX training from verified D06; this known local publisher independently approves these newly generated bytes; candidate only')
        loaded = store.load(trust.version, trust=trust, dataset=contract)
        loaded_raw, loaded_prices = loaded.predict_outputs(select_model_inputs(validation))
        np.testing.assert_allclose(loaded_raw, raw, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(loaded_prices, prices, rtol=1e-12, atol=1e-10)
        service = InferenceService(spec['family'], spec['family'],
            ArtifactReference(store.root, version, 'production', trust), DatasetReference(PATHS.approved_dataset,
                'production', contract['dataset_version'], contract['schema_version']), dataset_contract=contract, store=store)
        if service.error:
            raise RuntimeError(service.error.reason)
        # Every retrospective observation is checked, with no sampled population
        # or surrogate model. The service uses the same explicit version/inputs.
        service_raw, service_prices = [], []
        selected = select_model_inputs(validation)
        for i in range(len(validation)):
            result = service.predict(request_from_observation(validation.iloc[i], spec['family']), selected.iloc[[i]])
            if result['status'] != 'available':
                raise ValueError(f'Shared inference unavailable: {result["code"]}')
            service_raw.append(result['raw_model_output'])
            service_prices.append(result['pred_price'])
        np.testing.assert_allclose(service_raw, raw, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(service_prices, prices, rtol=1e-12, atol=1e-10)
        publication = dict(candidate_release_status='candidate_only_not_activated', store=str(store.root),
            namespace='production', version=version, independently_known_local_publisher=True,
            trust=dict(namespace=trust.namespace, version=trust.version, manifest_sha256=trust.manifest_sha256, provenance=trust.provenance),
            manifest_sha256=trust.manifest_sha256, payload_sha256=digest(store.versions / version / 'pipeline.joblib'),
            payload_bytes=(store.versions / version / 'pipeline.joblib').stat().st_size,
            parity=dict(rows=len(validation), raw_reload_max=float(np.max(np.abs(loaded_raw - raw))),
                price_reload_max=float(np.max(np.abs(loaded_prices - prices))),
                raw_service_max=float(np.max(np.abs(np.asarray(service_raw) - raw))),
                price_service_max=float(np.max(np.abs(np.asarray(service_prices) - prices))), rtol=1e-12, atol=1e-10))
        save(output / 'publication.json', publication)
        if (store.home / 'active.json').exists():
            raise ValueError('No active model pointer may be created')
    metadata = read(Path(spec['train_path']).parent / 'membership.json')
    ranges = lambda data: {c: [str(data[c].min().date()), str(data[c].max().date())]
        for c in ['feature_observation_date', 'target_observation_date']}
    result = dict(task=spec['task'], stage=spec['stage'], family=spec['family'], candidate_id=spec['candidate_id'],
        features=spec['features'], parameters=spec['parameters'], seed=42, fit_seconds=fit_seconds,
        cutoff=spec['cutoff'], endpoint=spec.get('endpoint'), training_date_ranges=ranges(train),
        evaluation_date_ranges=ranges(validation), purged_training_boundary_count=metadata['purged_training_boundary_count'],
        train_n=len(train), evaluation_n=len(validation), training=training, evaluation=evaluation,
        complexity=complexity, signature=signature, publication=publication,
        process_lifetime_resource_counters=WindowsResources(ROOT).sample(os.getpid()))
    save(output / 'result.json', result)
    save(output / 'success.json', dict(files={p.name: digest(p) for p in output.iterdir() if p.is_file()}))
    print(f'Completed {spec["task"]}: fit {fit_seconds:.3f}s; validation RMSE {evaluation["metrics"]["rmse"]:.8f}', flush=True)


def execute_job(run, spec, budget, monitor, limits):
    limits.before(monitor.sample())
    attempt = budget.begin(spec['task'])
    folder = run / 'jobs' / spec['task']
    folder.mkdir(parents=True)
    spec = dict(spec, attempt=attempt, run=str(run), authorization_sha256=budget.authorization)
    save(folder / 'spec.json', spec)
    started = time.perf_counter()
    samples, failure = [], None
    with (folder / 'worker.log').open('x', encoding='utf-8') as log:
        process = subprocess.Popen([sys.executable, '-m', 'src.models.controlled_training', '--worker', str(folder / 'spec.json')],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env={**os.environ,
                'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
        try:
            with (folder / 'resource_samples.jsonl').open('x', encoding='utf-8') as resource_log:
                while process.poll() is None:
                    try:
                        sample = dict(at_utc=utc(), **monitor.sample(process.pid))
                    except OSError:
                        if process.poll() is not None:
                            break
                        raise
                    samples.append(sample)
                    resource_log.write(json.dumps(sample) + '\n')
                    resource_log.flush()
                    reason = limits.during(sample)
                    if reason or time.perf_counter() - started > limits.worker_timeout_seconds:
                        failure = reason or 'worker timeout'
                        monitor.terminate_worker_tree(process.pid)
                        process.wait(timeout=30)
                        break
                    time.sleep(limits.sample_interval_seconds)
                returncode = process.wait()
        except BaseException:
            if process.poll() is None:
                monitor.terminate_worker_tree(process.pid)
                process.wait(timeout=30)
            budget.finish(spec['task'], attempt, 'resource_stopped', reason='interrupted or monitoring failure', elapsed_seconds=time.perf_counter() - started)
            raise
    outcome = 'resource_stopped' if failure else ('completed' if returncode == 0 else 'failed')
    resource = dict(elapsed_seconds=time.perf_counter() - started, sample_count=len(samples),
        peak_worker_private_bytes=max((r.get('process_private_bytes', 0) for r in samples), default=0),
        peak_worker_working_set_bytes=max((r.get('process_working_set_bytes', 0) for r in samples), default=0),
        minimum_available_physical_bytes=min((r['available_physical_bytes'] for r in samples), default=None),
        minimum_commit_headroom_bytes=min((r['commit_headroom_bytes'] for r in samples), default=None),
        peak_committed_bytes=max((r['committed_bytes'] for r in samples), default=0),
        limitation='200ms process/system samples may miss short spikes; separate child lifetime high-water marks are in result.json')
    save(folder / 'resources.json', resource)
    if outcome == 'completed':
        success = read(folder / 'outputs/success.json')
        if any(digest(folder / 'outputs' / name) != checksum for name, checksum in success['files'].items()):
            outcome = 'failed'
            failure = 'Worker evidence checksum mismatch'
    budget.finish(spec['task'], attempt, outcome, returncode=returncode, reason=failure,
        elapsed_seconds=resource['elapsed_seconds'])
    if outcome != 'completed':
        raise RuntimeError(f'{spec["task"]} stopped ({outcome}); attempt counted, no automatic retry; inspect {folder}')
    result = read(folder / 'outputs/result.json')
    result['resource_summary'] = resource
    print(f'{spec["task"]}: fit {result["fit_seconds"]:.3f}s, worker {resource["elapsed_seconds"]:.2f}s, '
          f'RMSE {result["evaluation"]["metrics"]["rmse"]:.4f}, budget {budget.attempted}/{budget.maximum}', flush=True)
    return result


def pooled_outputs(run, group, tasks):
    audits = [load_table(run / 'jobs' / task / 'outputs/evaluation_predictions.csv') for task in tasks]
    audit = pd.concat(audits, ignore_index=True)
    metrics = summarize_evaluation(audit)
    baseline = audit.copy()
    baseline['prediction'] = baseline.closing_price_birr
    relative = baseline_relative_metrics(audit, baseline)
    save(run / f'{group}_pooled.json', dict(metrics=metrics, persistence=summarize_evaluation(baseline),
        persistence_relative=relative, diagnostic=diagnostic_report(audit),
        policy='Metrics recomputed from aligned out-of-fold observations, not averaged fold errors'))
    table(run / f'{group}_oof_predictions.csv', audit)
    return dict(metrics=metrics, persistence_relative=relative)


def reuse_full_ablation(run, fold):
    source_task = 'C02-' + fold['fold_id']
    source = run / 'jobs' / source_task / 'outputs'
    result = read(source / 'result.json')
    train = load_table(run / 'partitions' / fold['fold_id'] / 'train.csv')
    validation = load_table(run / 'partitions' / fold['fold_id'] / 'validation.csv')
    full = make_ablation_pipeline('ridge', list(MODEL_INPUT_COLUMNS), {'alpha': 1.})
    pd.testing.assert_frame_equal(model_inputs(train), select_ablation_inputs(train, columns=list(MODEL_INPUT_COLUMNS)), check_exact=True)
    pd.testing.assert_frame_equal(model_inputs(validation), select_ablation_inputs(validation, columns=list(MODEL_INPUT_COLUMNS)), check_exact=True)
    signature = fit_signature(full, train, validation, 'ridge', list(MODEL_INPUT_COLUMNS))
    if signature != result['signature']:
        raise ValueError('C02/A00 exact data/configuration/preprocessing reuse proof failed')
    task = 'A00-' + fold['fold_id']
    target = run / 'jobs' / task
    target.mkdir()
    output = target / 'outputs'
    output.mkdir()
    for path in source.iterdir():
        if path.is_file() and path.name not in ['result.json', 'success.json', 'fit_entered.json', 'fit_completed.json']:
            shutil.copyfile(path, output / path.name)
    result = dict(result, task=task, stage='ablation', candidate_id='A00', reused_from=source_task,
        new_estimator_fit=False, original_fit_seconds=result['fit_seconds'], fit_seconds=0.)
    save(target / 'reuse_proof.json', dict(reused_from=source_task, signature=signature,
        frozen_training_driver_sha256=read(run / 'protocol.json')['training_driver_sha256'],
        selector_train_and_validation_values_exactly_equal=True,
        source_result_sha256=digest(source / 'result.json'), additional_fit_attempts=0))
    save(output / 'result.json', result)
    save(output / 'success.json', dict(files={p.name: digest(p) for p in output.iterdir() if p.is_file()}))
    return result


def freeze_selection(run, results):
    scores = [dict(candidate_id=r['candidate_id'], fold_id=r['task'].split('-')[-1],
        partition='validation', validation_endpoint=DEFAULT_WINDOWS[int(r['task'][-2:]) - 1][1],
        rmse_price=r['evaluation']['metrics']['rmse']) for r in results]
    selected = select_configurations(scores)
    decision = dict(frozen_at_utc=utc(), selected=selected,
        candidates={r['task']: dict(evaluation=r['evaluation'], fit_seconds=r['fit_seconds'],
            complexity=r['complexity']) for r in results},
        selection_metric=bounded_search_plan()['selection_metric'], tie_policy=bounded_search_plan()['tie_policy'],
        selection_scope=bounded_search_plan()['selection_scope'], retrospective_predictions_exist=False,
        score_sha256=hashlib.sha256(canonical(scores)).hexdigest(),
        protocol_sha256=digest(run / 'protocol.json'))
    save(run / 'candidate_scores.json', scores)
    save(run / 'frozen_selection.json', decision)
    save(run / 'selection_fingerprint.json', dict(sha256=digest(run / 'frozen_selection.json'),
        frozen_before_final_refits_and_retrospective_predictions=True))
    return selected


def prepare_final(run):
    # No retrospective outcomes are evaluated in the development/selection phase.
    if not (run / 'frozen_selection.json').is_file():
        raise ValueError('Selection must freeze before final partitions are prepared')
    frame, _, _ = load_validation_dataset()
    split = temporal_split(frame)
    train, test = split.train, split.test
    if len(train) != 6161 or len(test) != 2371:
        raise ValueError('Final population mismatch')
    folder = run / 'partitions/final'
    folder.mkdir()
    table(folder / 'train.csv', train)
    table(folder / 'retrospective_test.csv', test)
    a = split.audit
    count = int((a.feature_target_eligible & a.feature_observation_date.lt(DEFAULT_CUTOFF) & a.target_observation_date.ge(DEFAULT_CUTOFF)).sum())
    if count != 12:
        raise ValueError('Final boundary-purge count changed')
    save(folder / 'membership.json', dict(purged_training_boundary_count=count, train_count=len(train), validation_count=len(test),
        train_membership_sha256=membership(train), validation_membership_sha256=membership(test)))


def final_comparison(run, results):
    components = {r['family']: load_table(run / 'jobs' / r['task'] / 'outputs/evaluation_predictions.csv') for r in results}
    first = components['ridge'].sort_values('observation_id').reset_index(drop=True)
    prices = {}
    for family, audit in components.items():
        audit = audit.set_index('observation_id').loc[first.observation_id].reset_index()
        for column in ['observation_id', 'instrument_id', 'feature_observation_date', 'target_observation_date',
                       'target_price_t_plus_1', 'closing_price_birr']:
            if not first[column].equals(audit[column]):
                raise ValueError('Final model comparison has misaligned observations')
        prices[family] = audit.prediction.to_numpy()
    blend = first.copy()
    blend['prediction'] = fixed_blend_prices(prices)
    blend['raw_model_output'] = np.nan  # No single estimator output exists for a price blend.
    blend['predicted_change'] = blend.prediction - blend.closing_price_birr
    blend['predicted_return_decimal'] = blend.predicted_change / blend.closing_price_birr
    blend['predicted_price_per_kg'] = blend.prediction / 17
    blend['predicted_direction'] = np.sign(blend.predicted_change)
    table(run / 'blend_retrospective_predictions.csv', blend)
    baseline = first.copy()
    baseline['prediction'] = baseline.closing_price_birr
    model_metrics = {r['family']: r['evaluation'] for r in results}
    model_metrics['fixed_50_25_25'] = dict(metrics=summarize_evaluation(blend),
        persistence_relative=baseline_relative_metrics(blend, baseline),
        training_majority_reference=results[0]['evaluation']['training_majority_reference'],
        majority_direction_score=results[0]['evaluation']['majority_direction_score'])
    save(run / 'blend_diagnostics.json', diagnostic_report(blend))
    save(run / 'retrospective_comparison.json', dict(models=model_metrics, persistence=summarize_evaluation(baseline),
        n=len(first), cohort_policy='Exact same 2,371 approved observations for all models and baselines',
        period='Previously inspected 2025-2026 retrospective evaluation, not pristine unseen evidence',
        blend_policy='Fixed existing reconstructed-price 50/25/25; no weight fits or tuning'))
    return model_metrics


def readable_tables(run, validation_results, ablation_results, final_results):
    metric_names = ['mae', 'rmse', 'mape_pct', 'r2', 'directional_accuracy_pct']
    for name, rows in [('candidate_validation', validation_results), ('ablation_validation', ablation_results), ('final_retrospective', final_results)]:
        records = []
        for result in rows:
            record = dict(task=result['task'], family=result['family'], configuration=result['candidate_id'],
                train_n=result['train_n'], evaluation_n=result['evaluation_n'], features=len(result['features']),
                encoded_features=result['complexity']['encoded_feature_count'], purged=result['purged_training_boundary_count'],
                fit_seconds=result['fit_seconds'], reused_from=result.get('reused_from', ''),
                **{key: result['evaluation']['metrics'][key] for key in metric_names},
                training_rmse=result['training']['metrics']['rmse'],
                rmse_improvement_pct=result['evaluation']['persistence_relative']['rmse_improvement_pct'])
            if name == 'ablation_validation':
                full = next(r for r in rows if r['candidate_id'] == 'A00' and r['task'][-3:] == result['task'][-3:])
                record['rmse_minus_full_features'] = result['evaluation']['metrics']['rmse'] - full['evaluation']['metrics']['rmse']
            records.append(record)
        table(run / (name + '.csv'), pd.DataFrame(records))


def generate_figures(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures = run / 'figures'
    figures.mkdir()
    for table_name, title in [('candidate_validation', 'Development validation RMSE by fixed configuration/fold'),
                              ('ablation_validation', 'Fixed-alpha Ridge feature diagnostics; identical populations')]:
        data = load_table(run / (table_name + '.csv'))
        # Each group is the three actual fold scores, without invented smoothing.
        fig, ax = plt.subplots(figsize=(10, 5))
        for configuration, group in data.groupby('configuration', sort=True):
            ax.plot(group.task.str[-3:], group.rmse, marker='o', label=configuration)
        ax.set(xlabel='Development fold', ylabel='RMSE (code-defined ETB/feresula)', title=title)
        ax.legend(ncol=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(figures / (table_name + '.png'), dpi=150)
        plt.close(fig)
    comparison = read(run / 'retrospective_comparison.json')
    labels = ['persistence', *comparison['models']]
    values = [comparison['persistence']['rmse'], *[v['metrics']['rmse'] for v in comparison['models'].values()]]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(labels, values)
    ax.set(ylabel='RMSE (code-defined ETB/feresula)', title='Retrospective 2025-2026: same 2,371 observations')
    ax.tick_params(axis='x', labelrotation=15)
    fig.tight_layout()
    fig.savefig(figures / 'retrospective_rmse.png', dpi=150)
    plt.close(fig)


def run_experiment(run_id):
    if not run_id or len(run_id) > 40 or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in run_id):
        raise ValueError('Use a short lower-case immutable run label')
    approval = read(EVIDENCE / 'authorization.json')
    if (approval.get('approved') is not True or approval.get('maximum_real_fit_attempts') != AUTHORIZED_ATTEMPTS or
        approval.get('production_activation') is not False or approval.get('new_target_experiments') is not False):
        raise ValueError('Explicit bounded M06 authorization is required')
    protocol = preflight()
    if approval['authorization_attachment_sha256'] != read(EVIDENCE / 'baseline.json')['authorization_attachment_sha256']:
        raise ValueError('Authorization source differs from clean baseline')
    if any(os.environ.get(name) != '1' for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']):
        raise RuntimeError('Set process-local BLAS/OpenMP thread limits to one before real training')
    run = EVIDENCE / 'runs' / run_id
    if run.exists():
        raise FileExistsError('Run already exists; verify evidence, never overwrite or implicitly retry')
    budget = FitBudget(EVIDENCE / 'fit_budget.jsonl', digest(EVIDENCE / 'authorization.json'))
    if budget.attempted:
        raise RuntimeError('This authorization already has attempts; no automatic second experiment/retry')
    lock = EVIDENCE / '.run.lock'
    with lock.open('x') as stream:
        stream.write(str(os.getpid()))
    started = time.perf_counter()
    try:
        run.mkdir(parents=True)
        save(run / 'protocol.json', protocol)
        save(run / 'authorization.json', approval)
        folds = prepare_development(run)
        monitor, limits = WindowsResources(ROOT), ResourceLimits()
        candidates = bounded_search_plan()['candidates']
        validation_results, ablation_results = [], []
        for fold in folds:
            for candidate in candidates:
                task = candidate['candidate_id'] + '-' + fold['fold_id']
                spec = dict(task=task, stage='validation', candidate_id=candidate['candidate_id'], family=candidate['kind'],
                    parameters=candidate['parameters'], features=list(MODEL_INPUT_COLUMNS), cutoff=fold['cutoff'], endpoint=fold['endpoint'],
                    source_git_commit=protocol['source_git_commit'],
                    train_path=str(run / 'partitions' / fold['fold_id'] / 'train.csv'),
                    validation_path=str(run / 'partitions' / fold['fold_id'] / 'validation.csv'))
                validation_results.append(execute_job(run, spec, budget, monitor, limits))
        for candidate in candidates:
            pooled_outputs(run, candidate['candidate_id'], [candidate['candidate_id'] + '-' + f['fold_id'] for f in folds])
        selected = freeze_selection(run, validation_results)
        for fold in folds:
            ablation_results.append(reuse_full_ablation(run, fold))
            for configuration in ablation_configurations()[1:]:
                task = configuration['configuration_id'] + '-' + fold['fold_id']
                spec = dict(task=task, stage='ablation', candidate_id=configuration['configuration_id'], family='ridge',
                    parameters={'alpha': 1.}, features=configuration['features'], cutoff=fold['cutoff'], endpoint=fold['endpoint'],
                    source_git_commit=protocol['source_git_commit'],
                    train_path=str(run / 'partitions' / fold['fold_id'] / 'train.csv'),
                    validation_path=str(run / 'partitions' / fold['fold_id'] / 'validation.csv'))
                ablation_results.append(execute_job(run, spec, budget, monitor, limits))
        for configuration in ablation_configurations():
            pooled_outputs(run, configuration['configuration_id'], [configuration['configuration_id'] + '-' + f['fold_id'] for f in folds])
        prepare_final(run)
        final_results = []
        for family in ['ridge', 'random_forest', 'xgboost']:
            choice = next(c for c in candidates if c['candidate_id'] == selected[family]['candidate_id'])
            spec = dict(task='final-' + family, stage='final', candidate_id=choice['candidate_id'], family=family,
                parameters=choice['parameters'], features=list(MODEL_INPUT_COLUMNS), cutoff=DEFAULT_CUTOFF, endpoint=None,
                source_git_commit=protocol['source_git_commit'], selection_sha256=digest(run / 'frozen_selection.json'),
                train_path=str(run / 'partitions/final/train.csv'), validation_path=str(run / 'partitions/final/retrospective_test.csv'))
            final_results.append(execute_job(run, spec, budget, monitor, limits))
        final_comparison(run, final_results)
        readable_tables(run, validation_results, ablation_results, final_results)
        generate_figures(run)
        verify_protected(read(EVIDENCE / 'baseline.json'))
        summary = dict(status='experiment_completed_candidate_only', completed_at_utc=utc(),
            total_experiment_seconds=time.perf_counter() - started,
            estimator_fit_seconds=sum(r['fit_seconds'] for r in validation_results + ablation_results + final_results),
            budget=budget.summary(), reused_full_feature_fits=3, selected=selected,
            publications=[r['publication'] for r in final_results],
            production_activation=False, serving_default_changed=False,
            limitations=['Previously inspected retrospective testing', 'No independent raw-vs-ratio target experiment',
                'No M07 significance or trading profitability evidence'])
        save(run / 'summary.json', summary)
        save(run / 'evidence_manifest.json', dict(files={p.relative_to(run).as_posix(): digest(p)
            for p in run.rglob('*') if p.is_file() and '__pycache__' not in p.parts}))
        print(json.dumps(summary, indent=2), flush=True)
        return run
    except BaseException as exc:
        if run.exists() and not (run / 'stopped.json').exists():
            save(run / 'stopped.json', dict(at_utc=utc(), reason=f'{type(exc).__name__}: {exc}',
                budget=budget.summary(), policy='No automatic retry; all issued attempts count; preserve completed evidence'))
        raise
    finally:
        lock.unlink()


def verify_run(run):
    """Recompute every published score from saved exact predictions; zero fits."""
    run = Path(run).resolve()
    if not run.is_relative_to(EVIDENCE.resolve()):
        raise ValueError('Run must be within M06 evidence')
    manifest = read(run / 'evidence_manifest.json')
    for name, expected in manifest['files'].items():
        if digest(run / name) != expected:
            raise ValueError(f'Run evidence hash mismatch: {name}')
    verify_protected(read(EVIDENCE / 'baseline.json'))
    if digest(run / 'frozen_selection.json') != read(run / 'selection_fingerprint.json')['sha256']:
        raise ValueError('Frozen selection hash changed')
    checked = 0
    for result_path in sorted((run / 'jobs').glob('*/outputs/result.json')):
        result = read(result_path)
        for filename, key in [('training_predictions.csv', 'training'), ('evaluation_predictions.csv', 'evaluation')]:
            audit = load_table(result_path.parent / filename)
            actual = plain(summarize_evaluation(audit))
            if actual != result[key]['metrics']:
                raise ValueError(f'Saved score does not reproduce: {result["task"]}/{key}')
            checked += len(audit)
    publications = []
    for entry in read(run / 'summary.json')['publications']:
        store = ArtifactStore(entry['store'], 'production')
        # Known local training provenance comes from this reviewed run, never
        # automatic trust discovery in dashboard/readiness configuration.
        from src.models.artifacts import TrustApproval
        trust = TrustApproval(**entry['trust'])
        loaded = store.load(entry['version'], trust=trust, dataset=read(run / 'protocol.json')['dataset'])
        frame = load_table(run / 'partitions/final/retrospective_test.csv')
        raw, prices = loaded.predict_outputs(select_model_inputs(frame))
        family = loaded.manifest['model_family']
        audit = load_table(run / 'jobs' / ('final-' + family) / 'outputs/evaluation_predictions.csv').set_index('observation_id').loc[frame.observation_id]
        np.testing.assert_allclose(raw, audit.raw_model_output, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(prices, audit.prediction, rtol=1e-12, atol=1e-10)
        if (store.home / 'active.json').exists():
            raise ValueError('Candidate store must remain inactive')
        publications.append(entry['version'])
    return dict(status='verified', prediction_rows_recomputed=checked, verified_candidate_versions=publications,
        evidence_files=len(manifest['files']), dataset_files=28, real_fit_attempts_added=0,
        production_activation=False, protected_unchanged=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight', action='store_true')
    group.add_argument('--execute-approved', metavar='RUN_ID')
    group.add_argument('--verify-run', type=Path)
    group.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(plain(preflight()), indent=2))
    elif args.execute_approved:
        run_experiment(args.execute_approved)
    elif args.verify_run:
        print(json.dumps(verify_run(args.verify_run), indent=2))
    else:
        worker(args.worker)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc(file=sys.stdout)
        raise SystemExit(1)
