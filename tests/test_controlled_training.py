"""M06 control-plane regressions: no real-data estimator fits in tests."""
import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.models.controlled_training import (FitBudget, save, read, canonical, parameter_state,
    table, load_table, fit_signature, prediction_evidence, freeze_selection)
from src.models.training_resources import ResourceLimits, WindowsResources
from src.models.temporal_validation import bounded_search_plan, make_model_pipeline
from src.models.feature_diagnostics import make_ablation_pipeline, ablation_configurations
from src.target_preparation import MODEL_INPUT_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('m06_generated_test_fixture', ROOT / 'reports/validation/Q02/integration_fixture.py')
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


def test_every_attempt_including_failure_consumes_budget_and_no_automatic_retry(tmp_path):
    budget = FitBudget(tmp_path / 'ledger.jsonl', 'a' * 64, maximum=2)
    first = budget.begin('C01-F01')
    budget.finish('C01-F01', first, 'failed', reason='synthetic fixture failure')
    with pytest.raises(RuntimeError, match='automatically retried'):
        budget.begin('C01-F01')
    second = budget.begin('C02-F01')
    budget.finish('C02-F01', second, 'completed')
    with pytest.raises(RuntimeError, match='No authorized'):
        budget.begin('C03-F01')
    recovered = FitBudget(budget.path, 'a' * 64, maximum=2)
    assert recovered.summary() == dict(authorized=2, attempted=2, completed=1, failed=1,
        resource_stopped=0, unresolved=0, retries=0, remaining=0)


def test_unfinished_attempt_counts_and_outcome_is_unique(tmp_path):
    budget = FitBudget(tmp_path / 'ledger.jsonl', 'b' * 64)
    index = budget.begin('incomplete')
    assert FitBudget(budget.path, 'b' * 64).summary()['unresolved'] == 1
    with pytest.raises(ValueError, match='no recorded'):
        budget.finish('other', index, 'completed')
    budget.finish('incomplete', index, 'resource_stopped', reason='test resource stop')
    with pytest.raises(ValueError, match='already has'):
        budget.finish('incomplete', index, 'completed')


@pytest.mark.parametrize('fault', ['checksum', 'sequence', 'authorization', 'truncated'])
def test_corrupt_budget_ledger_is_never_reset(tmp_path, fault):
    budget = FitBudget(tmp_path / 'ledger.jsonl', 'c' * 64)
    budget.begin('one')
    original = budget.path.read_text()
    if fault == 'truncated':
        budget.path.write_text(original[:30])
    elif fault == 'authorization':
        with pytest.raises(ValueError): FitBudget(budget.path, 'd' * 64)
        return
    else:
        item = json.loads(original)
        item['task' if fault == 'checksum' else 'sequence'] = 'changed'
        budget.path.write_text(json.dumps(item) + '\n')
    with pytest.raises((ValueError, json.JSONDecodeError)):
        FitBudget(budget.path, 'c' * 64)


def sample():
    return dict(available_physical_bytes=1024**3, commit_headroom_bytes=8 * 1024**3,
        committed_bytes=12 * 1024**3, commit_limit_bytes=20 * 1024**3,
        disk_free_bytes=10 * 1024**3, process_private_bytes=100 * 1024**2,
        process_working_set_bytes=100 * 1024**2)


@pytest.mark.parametrize('field', ['available_physical_bytes', 'commit_headroom_bytes', 'disk_free_bytes'])
def test_low_resources_fail_before_attempt(field):
    limits = ResourceLimits()
    limits.before(sample())
    value = sample()
    value[field] = 0
    with pytest.raises(RuntimeError, match='Pre-fit resource'):
        limits.before(value)
    assert limits.during(value)


@pytest.mark.parametrize('field', ['process_private_bytes', 'process_working_set_bytes'])
def test_worker_peak_limits_stop_without_population_or_model_changes(field):
    value = sample()
    value[field] = 4 * 1024**3
    assert field in ResourceLimits().during(value)
    assert ResourceLimits().during(sample()) is None


def test_windows_actual_resource_probe_has_physical_commit_and_process_counters():
    # No estimator or data reads; this project runs its real workload on Windows.
    import os
    if os.name != 'nt':
        with pytest.raises(RuntimeError): WindowsResources(ROOT)
        return
    counters = WindowsResources(ROOT).sample(os.getpid())
    assert counters['available_physical_bytes'] > 0
    assert counters['commit_limit_bytes'] > counters['committed_bytes'] > 0
    assert counters['process_lifetime_peak_working_set_bytes'] >= counters['process_working_set_bytes'] > 0
    assert counters['process_private_bytes'] > 0


def test_exclusive_evidence_writes_and_parameter_nan_is_not_a_numeric_metric(tmp_path):
    path = tmp_path / 'evidence.json'
    save(path, {'n': np.int64(3), 'seed': 42})
    assert read(path) == {'n': 3, 'seed': 42}
    with pytest.raises(FileExistsError): save(path, {})
    with pytest.raises(ValueError): canonical({'prediction': np.inf})
    assert parameter_state({'missing': np.nan, 'dtype': np.float64}) == {
        'missing': {'nonfinite_constructor_parameter': 'nan'}, 'dtype': 'numpy.float64'}


def test_partition_roundtrip_preserves_unknowns_and_checksums(tmp_path):
    frame = pd.DataFrame(dict(date=pd.to_datetime(['2023-01-01', None]),
        number=[1.2345678901234567, np.nan], flag=[True, False], text=['NA', '']))
    path = tmp_path / 'partition.csv'
    table(path, frame)
    pd.testing.assert_frame_equal(frame, load_table(path), check_exact=True)
    with path.open('a') as stream: stream.write('\n')
    with pytest.raises(ValueError, match='hash mismatch'): load_table(path)


def test_full_ablation_reuse_proof_requires_exact_effective_inputs_and_configuration():
    frame = fixture.make_frame()
    fold = fixture.folds(frame)[1]
    train, validation = fold.train, fold.validation
    full = make_model_pipeline('ridge', {'alpha': 1.})
    ablation = make_ablation_pipeline('ridge', list(MODEL_INPUT_COLUMNS), {'alpha': 1.})
    signature = fit_signature(full, train, validation, 'ridge', list(MODEL_INPUT_COLUMNS))
    assert signature == fit_signature(ablation, train, validation, 'ridge', list(MODEL_INPUT_COLUMNS))
    assert signature != fit_signature(make_model_pipeline('ridge', {'alpha': 10.}), train, validation, 'ridge', list(MODEL_INPUT_COLUMNS))
    changed = train.copy()
    changed.loc[changed.index[0], 'volume_ton'] += .1
    assert signature != fit_signature(full, changed, validation, 'ridge', list(MODEL_INPUT_COLUMNS))
    assert signature != fit_signature(full, train.iloc[::-1], validation, 'ridge', list(MODEL_INPUT_COLUMNS))
    assert len(ablation_configurations()) == 7 and bounded_search_plan()['validation_model_fits'] == 27


@pytest.mark.parametrize('family', ['ridge', 'random_forest', 'xgboost'])
def test_generated_fit_evidence_alignment_metrics_and_raw_representation(tmp_path, family):
    frame = fixture.make_frame()
    fold = fixture.folds(frame)[1]
    case = fixture.make_case(frame, fold, family)
    validation = fold.validation.iloc[:7]
    audit, result, raw, prices = prediction_evidence(case['pipeline'], family, validation,
        set(case['training_frame'].instrument_id), tmp_path / 'predictions.csv')
    expected = raw if family == 'ridge' else raw * validation.closing_price_birr.to_numpy()
    np.testing.assert_array_equal(expected, prices)
    assert result['metrics']['n'] == len(audit) == 7
    assert set(audit.observation_id) == set(validation.observation_id)
    scalar = fixture.scalar_metrics(audit.target_price_t_plus_1, audit.prediction, audit.closing_price_birr)
    for key, value in scalar.items():
        assert result['metrics'][key] == pytest.approx(value, rel=1e-12, abs=1e-10)


def test_selection_is_exclusive_complete_and_frozen_before_retrospective_results(tmp_path):
    save(tmp_path / 'protocol.json', {'seed': 42})
    rows = []
    for candidate in bounded_search_plan()['candidates']:
        for index in range(1, 4):
            rows.append(dict(task=candidate['candidate_id'] + f'-F{index:02d}',
                candidate_id=candidate['candidate_id'], evaluation={'metrics': {'rmse': 100.}}, fit_seconds=.1, complexity={}))
    selected = freeze_selection(tmp_path, rows)
    assert {k: v['candidate_id'] for k, v in selected.items()} == {'ridge': 'C01', 'random_forest': 'C04', 'xgboost': 'C06'}
    assert read(tmp_path / 'frozen_selection.json')['retrospective_predictions_exist'] is False
    assert read(tmp_path / 'selection_fingerprint.json')['frozen_before_final_refits_and_retrospective_predictions']
    with pytest.raises(FileExistsError): freeze_selection(tmp_path, rows)


def test_generated_worker_completes_exact_evidence_without_real_data_or_publication(tmp_path, monkeypatch):
    import hashlib
    import src.models.controlled_training as controlled
    monkeypatch.setattr(controlled, 'EVIDENCE', tmp_path)
    monkeypatch.setattr(controlled, 'WindowsResources', lambda path: Mock(sample=lambda pid: {'process_private_bytes': 1}))
    frame = fixture.make_frame()
    fold = fixture.folds(frame)[1]
    run = tmp_path / 'generated-run'
    run.mkdir()
    parts = run / 'partitions'
    parts.mkdir()
    table(parts / 'train.csv', fold.train)
    table(parts / 'validation.csv', fold.validation.iloc[:7])
    save(parts / 'membership.json', {'purged_training_boundary_count': 1})
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() for name in controlled.TRAINING_FILES}
    save(run / 'protocol.json', {'training_driver_sha256': hashes})
    budget = FitBudget(tmp_path / 'fit_budget.jsonl', 'e' * 64)
    attempt = budget.begin('generated-ridge')
    folder = run / 'jobs/generated-ridge'
    folder.mkdir(parents=True)
    save(folder / 'spec.json', dict(run=str(run), authorization_sha256='e' * 64, task='generated-ridge', attempt=attempt,
        stage='validation', candidate_id='C02', family='ridge', parameters={'alpha': 1.},
        features=list(MODEL_INPUT_COLUMNS), cutoff=fold.cutoff, endpoint=fold.endpoint,
        train_path=str(parts / 'train.csv'), validation_path=str(parts / 'validation.csv')))
    controlled.worker(folder / 'spec.json')
    result = read(folder / 'outputs/result.json')
    assert result['evaluation']['metrics']['n'] == 7 and result['publication'] is None
    assert result['fit_seconds'] > 0
    audit = load_table(folder / 'outputs/evaluation_predictions.csv')
    assert controlled.plain(controlled.summarize_evaluation(audit)) == result['evaluation']['metrics']
    assert read(folder / 'outputs/success.json')['files']['result.json'] == controlled.digest(folder / 'outputs/result.json')
    with pytest.raises(FileExistsError): controlled.worker(folder / 'spec.json')


def test_resource_stop_terminates_current_worker_and_counts_attempt_without_retry(tmp_path, monkeypatch):
    import src.models.controlled_training as controlled
    run = tmp_path / 'run'
    run.mkdir()
    class Process:
        pid = 123
        returncode = None
        def poll(self): return self.returncode
        def terminate(self): self.returncode = -1
        def wait(self, timeout=None): return self.returncode
    process = Process()
    monkeypatch.setattr(controlled.subprocess, 'Popen', lambda *args, **kwargs: process)
    healthy = sample()
    low = dict(healthy, available_physical_bytes=0)
    monitor = Mock(sample=Mock(side_effect=[healthy, low]))
    monitor.terminate_worker_tree.side_effect = lambda pid: process.terminate()
    budget = FitBudget(tmp_path / 'ledger.jsonl', 'f' * 64)
    with pytest.raises(RuntimeError, match='resource_stopped'):
        controlled.execute_job(run, {'task': 'stop-test'}, budget, monitor, ResourceLimits())
    assert process.returncode == -1 and budget.summary()['attempted'] == 1
    assert budget.summary()['resource_stopped'] == 1 and budget.summary()['remaining'] == 50


def test_real_venv_interpreter_allocation_is_counted_and_tree_stop_leaves_no_child(tmp_path):
    import os
    import subprocess
    import sys
    import time
    if os.name != 'nt':
        with pytest.raises(RuntimeError): WindowsResources(ROOT)
        return
    marker = tmp_path / 'allocated.json'
    code = ('import json,os,sys,time; from pathlib import Path; '
        'allocation=bytearray(64*1024**2); '
        'Path(sys.argv[1]).write_text(json.dumps({"pid":os.getpid(),"bytes":len(allocation)})); '
        'time.sleep(30)')
    process = subprocess.Popen([sys.executable, '-c', code, str(marker)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    monitor = WindowsResources(ROOT)
    try:
        deadline = time.monotonic() + 10
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(.05)
        assert marker.exists(), 'Generated memory probe did not start'
        actual_pid = read(marker)['pid']
        measured = monitor.sample(process.pid)
        assert actual_pid in measured['process_ids']
        assert measured['process_private_bytes'] >= 64 * 1024**2
        assert measured['process_private_bytes'] == sum(row['process_private_bytes'] for row in measured['process_tree'])
        monitor.terminate_worker_tree(process.pid)
        process.wait(timeout=10)
        deadline = time.monotonic() + 5
        while monitor.is_running(actual_pid) and time.monotonic() < deadline:
            time.sleep(.05)
        assert not monitor.is_running(actual_pid), 'Interpreter must not survive launcher termination'
    finally:
        if process.poll() is None:
            monitor.terminate_worker_tree(process.pid)
            process.wait(timeout=10)


def test_git_rule_exception_preserves_original_prefix_and_rejects_other_changes(tmp_path, monkeypatch):
    import hashlib
    import src.models.controlled_training as controlled
    monkeypatch.setattr(controlled, 'ROOT', tmp_path)
    original = b'# Original rules\r\n/data/processed/versions/** -text\r\n'
    path = tmp_path / '.gitattributes'
    baseline = {'protected_sha256': {'.gitattributes': hashlib.sha256(original).hexdigest()}, 'original_source_sha256': {}}
    path.write_bytes(original)
    controlled.verify_protected(baseline)
    path.write_bytes(original + controlled.ATTRIBUTE_SUFFIX)
    controlled.verify_protected(baseline)
    path.write_bytes(original + controlled.ATTRIBUTE_SUFFIX + b'/unrelated/** -text\n')
    with pytest.raises(ValueError, match='Protected file changed'):
        controlled.verify_protected(baseline)
