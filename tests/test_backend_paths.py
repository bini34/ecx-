"""B01 deterministic path, import, contract and preserved-behavior regressions."""
import ast
import json
import inspect
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.paths import PATHS,PROJECT_ROOT,ProjectPaths,resolve_path,require_file
from src.contracts import DatasetReference,FEATURE_COLUMNS,INSTRUMENT_COLUMNS
from src.data_access import load_legacy_history,symbol_window
from src.target_preparation import MODEL_INPUT_COLUMNS
from src.models.prediction_availability import PredictionUnavailable,NO_MODEL_REASON
import src.simulation.trading_engine as engine

ROOT=Path(__file__).resolve().parents[1]


def frame(n=40):
    return pd.DataFrame(dict(trade_date=pd.date_range('2023-01-01',periods=n).strftime('%Y-%m-%d'),
        symbol='TEST',closing_price_birr=3000+100*np.sin(np.arange(n)),volume_ton=2.))


def test_project_defaults_are_absolute_and_cwd_independent(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert PROJECT_ROOT==ROOT and PATHS.root==ROOT
    for name in ['raw','raw_workbook','processed','legacy_cleaned','legacy_features',
                 'versioned_datasets','approved_dataset','models','legacy_models',
                 'model_artifacts','artifact_versions','tables','figures','validation','temporary','images','docs']:
        assert getattr(PATHS,name).is_absolute() and getattr(PATHS,name).is_relative_to(ROOT)
    assert PATHS.legacy_features.parent!=PATHS.approved_dataset


def test_custom_root_with_spaces_never_creates_outputs(tmp_path):
    root=tmp_path/'explicit project with spaces'
    paths=ProjectPaths(root)
    assert paths.raw_workbook==root/'data/raw/ecx_coffee_data_2021_2026.xlsx'
    assert paths.temporary==root/'reports/tmp' and not root.exists()


def test_explicit_relative_and_absolute_paths_never_use_defaults(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    source=tmp_path/'provided with spaces.csv';source.write_text('sample\n1\n')
    assert require_file(source.name,default=PATHS.raw_workbook)==source
    assert resolve_path(source,default=PATHS.legacy_features)==source
    assert resolve_path('child',base=tmp_path)==tmp_path/'child'
    with pytest.raises(FileNotFoundError):require_file('missing.csv',default=PATHS.legacy_cleaned)
    with pytest.raises(IsADirectoryError):require_file(tmp_path)


@pytest.mark.parametrize('value',[True,12,1.5,b'file.csv',object()])
def test_invalid_path_types_are_explicit(value):
    with pytest.raises(TypeError):resolve_path(value)


@pytest.mark.parametrize('value',['','   ','bad\x00name'])
def test_invalid_path_values_are_explicit(value):
    with pytest.raises(ValueError):resolve_path(value)


def test_shared_legacy_loader_preserves_dates_values_and_explicit_input(tmp_path):
    data=frame();source=tmp_path/'supplied history.csv';data.to_csv(source,index=False)
    expected=data.copy();expected.trade_date=pd.to_datetime(expected.trade_date)
    before=Path.cwd()
    result=load_legacy_history(DatasetReference(source,'legacy'))
    pd.testing.assert_frame_equal(result,expected)
    selected=symbol_window(result,'TEST','2023-01-10')
    pd.testing.assert_frame_equal(selected,expected.iloc[9:].reset_index(drop=True))
    assert Path.cwd()==before
    with pytest.raises(FileNotFoundError):load_legacy_history(DatasetReference(tmp_path/'absent.csv','legacy'))


def test_versioned_data_cannot_silently_enter_legacy_loader(tmp_path):
    with pytest.raises(ValueError):load_legacy_history(DatasetReference(PATHS.approved_dataset,'production'))
    (tmp_path/'manifest.json').write_text('{}')
    data=tmp_path/'daily.csv';frame().to_csv(data,index=False)
    with pytest.raises(ValueError,match='D06'):load_legacy_history(DatasetReference(data,'legacy'))


def test_configuration_and_schema_references_are_consistent():
    from src.dataset_pipeline import ROOT as pipeline_root
    from src.models.temporal_validation import DEFAULT_DATASET
    from src.models.temporal_split import DEFAULT_DATA_PATH
    assert pipeline_root==PATHS.root and DEFAULT_DATASET==PATHS.approved_dataset
    assert DEFAULT_DATA_PATH==PATHS.validation/'D05/targets.csv'
    assert FEATURE_COLUMNS is MODEL_INPUT_COLUMNS and len(FEATURE_COLUMNS)==51
    assert INSTRUMENT_COLUMNS==('symbol','warehouse','production_year')
    from src.config import INITIAL_CAPITAL,TRANSACTION_FEE_PCT,MIN_HOLD_BARS,ML_THRESHOLD
    from scripts import fee_hurdle_experiment as hurdle,lubpaa4_per_trade_analysis as per_trade
    assert hurdle.INITIAL_CAPITAL==per_trade.INITIAL_CAPITAL==engine.ECXTradingSimulator().initial_cash==INITIAL_CAPITAL
    assert per_trade.FEE_RATE==engine.ECXTradingSimulator().transaction_fee_pct==TRANSACTION_FEE_PCT==.002
    assert hurdle.MIN_HOLD_BARS==per_trade.MIN_HOLD_BARS==MIN_HOLD_BARS==5
    assert per_trade.ML_THRESHOLD==ML_THRESHOLD==.01


def test_explicit_backtest_source_is_used_and_missing_source_never_falls_back(tmp_path,monkeypatch):
    from t03_support import source_for_prices
    prices=10+np.arange(80)*.1
    first=source_for_prices(prices,symbol='TEST');second=source_for_prices(prices*2,symbol='TEST')
    left=engine.backtest_strategies(first,'TEST',start_date='2023-01-01',execute=True)
    right=engine.backtest_strategies(second,'TEST',start_date='2023-01-01',execute=True)
    assert left['benchmark_status']['status']==right['benchmark_status']['status']=='executed'
    assert not left['equity_df'].equals(right['equity_df'])
    reader=Mock(side_effect=AssertionError('No legacy override may be read'))
    monkeypatch.setattr(engine.pd,'read_csv',reader)
    for path in [tmp_path/'missing.csv',tmp_path/'explicit.csv']:
        result=engine.backtest_strategies(first,'TEST',feature_path=path)
        assert result['code']=='incompatible_source' and result['stats']=={}
    reader.assert_not_called()



def test_legacy_and_synthetic_artifacts_remain_unavailable(monkeypatch,tmp_path):
    from src.models.artifacts import ArtifactStore,LegacyArtifactError
    import joblib
    loader=Mock(side_effect=AssertionError('No deserialization'))
    monkeypatch.setattr(joblib,'load',loader)
    with pytest.raises(LegacyArtifactError):ArtifactStore(PATHS.legacy_models)
    with pytest.raises(PredictionUnavailable,match='no compatible trained model'):
        engine.get_ml_predictions_for_symbol(frame())
    with pytest.raises(PredictionUnavailable,match='synthetic'):
        engine.get_ml_predictions_for_symbol(frame(),artifact_store=ArtifactStore(tmp_path,'synthetic'))
    loader.assert_not_called()


def test_artifact_defaults_match_M05_production_namespace_without_creating_it():
    from src.models.artifacts import ArtifactStore
    store=ArtifactStore(PATHS.model_artifacts,'production')
    assert store.home==PATHS.production_artifacts and store.versions==PATHS.artifact_versions


def test_valid_non_ML_backtest_matches_exact_P01_reference():
    source=subprocess.check_output(['git','show','812f77a:src/simulation/trading_engine.py'],cwd=ROOT,text=True)
    tree=ast.parse(source)
    old_class=next(n for n in tree.body if getattr(n,'name',None)=='ECXTradingSimulator')
    new_tree=ast.parse((ROOT/'src/simulation/trading_engine.py').read_text())
    new_class=next(n for n in new_tree.body if getattr(n,'name',None)=='ECXTradingSimulator')
    original={}
    exec(compile(ast.Module(body=[old_class],type_ignores=[]),'<trusted P01 class>','exec'),original)
    # T01 authorizes validated exact orders and an optional symbol universe.
    # Preserve every existing positional parameter/default; only the approved
    # keyword-only boundary may extend the public constructor contract.
    old_parameters=inspect.signature(original['ECXTradingSimulator']).parameters
    new_parameters=inspect.signature(engine.ECXTradingSimulator).parameters
    assert list(new_parameters)==list(old_parameters)+['allowed_symbols']
    for name,param in old_parameters.items():assert new_parameters[name]==param
    assert new_parameters['allowed_symbols'].kind==inspect.Parameter.KEYWORD_ONLY
    assert new_parameters['allowed_symbols'].default is None
    # Retain the historical metric/strategy comparison below, with the shared
    # approved engine on both sides. Class-body identity would freeze the very
    # resizing and partial-mutation defects T01 is required to correct.
    # T04 explicitly authorizes correcting the confirmed return/risk/drawdown
    # defects. Preserve the independent constructor/class/execution checks;
    # verify shared delegation instead of freezing the incorrect metric AST.
    for name in ('compute_equity_metrics','get_strategy_stats'):
        function=next(n for n in new_tree.body if getattr(n,'name',None)==name)
        assert not any(isinstance(n,ast.BinOp) for n in ast.walk(function))
    from src.simulation.performance import report_from_values,display_metrics
    reference_account=engine.ECXTradingSimulator(100.)
    dated_nav=pd.Series([100.,110.,99.],index=pd.date_range('2023-01-01',periods=3))
    expected=display_metrics(report_from_values(dated_nav,100.,reference_account))
    assert engine.compute_equity_metrics(dated_nav,100.,reference_account)==expected
    assert engine.get_strategy_stats(dated_nav,100.,reference_account)==expected
    approved=ast.parse(subprocess.check_output(['git','show','e18e2e3:src/simulation/trading_engine.py'],cwd=ROOT,text=True))
    approved_class=next(n for n in approved.body if getattr(n,'name',None)=='ECXTradingSimulator')
    assert ast.dump(approved_class)==ast.dump(new_class)
    from t03_support import source_for_prices
    source=source_for_prices(np.linspace(10.,20.,80),symbol='TEST')
    result=engine.backtest_strategies(source,'TEST',start_date='2023-01-01',execute=True)
    assert result['equity_df'].date.iloc[0]==pd.Timestamp('2023-01-01')
    assert result['benchmark_status']['execution_date']=='2023-01-02'
    benchmark=result['accounts']['buy_and_hold']
    assert benchmark.trade_history[0]['volume_ton']==50
    assert benchmark.trade_history[0]['price_feresula']==source.observations('TEST','2023-01-01').closing_price_birr.iloc[1]



def test_fresh_imports_are_read_only_and_preserve_process_state(tmp_path):
    modules=[str(p.relative_to(ROOT).with_suffix('')).replace('\\','/').replace('/','.')
        for directory in ['src','scripts','app'] for p in (ROOT/directory).rglob('*.py') if '__pycache__' not in p.parts]
    program=r'''
import builtins,io,json,os,pathlib,sys,importlib
import numpy as np,pandas,sklearn,joblib,xgboost,streamlit,matplotlib.pyplot as plt,plotly.io as pio
from unittest.mock import patch
cwd=os.getcwd();search=list(sys.path);rng=np.random.get_state();style=dict(plt.rcParams)
pio.templates.default='plotly_white'
def no_write(*a,**kw):raise AssertionError('Filesystem/CWD mutation on reusable import: '+str(a[:1]))
opening=builtins.open;io_open=io.open
def guarded_open(file,mode='r',*a,**kw):
    if any(flag in mode for flag in 'wax+'):no_write(file)
    return opening(file,mode,*a,**kw)
def guarded_io(file,mode='r',*a,**kw):
    if any(flag in mode for flag in 'wax+'):no_write(file)
    return io_open(file,mode,*a,**kw)
with patch('builtins.open',guarded_open),patch('io.open',guarded_io),patch('os.mkdir',no_write),patch('os.makedirs',no_write),patch('os.chdir',no_write),patch('joblib.load',no_write),patch('joblib.dump',no_write):
    for name in json.loads(sys.argv[1]):importlib.import_module(name)
assert os.getcwd()==cwd and sys.path==search
assert pio.templates.default=='plotly_white' and dict(plt.rcParams)==style
after=np.random.get_state()
assert rng[0]==after[0] and np.array_equal(rng[1],after[1]) and rng[2:]==after[2:]
print(json.dumps(dict(imported=len(json.loads(sys.argv[1])),cwd_preserved=True,read_only=True)))
'''
    env=dict(os.environ,PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(tmp_path/'mpl cache'),
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    result=subprocess.run([sys.executable,'-c',program,json.dumps(modules)],cwd=tmp_path,env=env,capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1])['read_only']


@pytest.mark.parametrize('script',['src/data_preprocessing.py','src/feature_engineering.py',
    'src/target_preparation.py','src/dataset_pipeline.py','src/eda_analysis.py',
    'scripts/fee_hurdle_experiment.py','scripts/lubpaa4_per_trade_analysis.py',
    'scripts/oos_multi_contract.py','scripts/raw_vs_ratio_target_comparison.py',
    'scripts/generate_placeholder_figures.py'])
def test_direct_cli_help_from_another_cwd_with_spaces(script,tmp_path):
    folder=tmp_path/'caller directory with spaces';folder.mkdir()
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    env.pop('PYTHONPATH',None)
    result=subprocess.run([sys.executable,str(ROOT/script),'--help'],cwd=folder,env=env,
        capture_output=True,text=True,timeout=90)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'usage:' in result.stdout and list(folder.iterdir())==[]


def test_all_six_app_pages_work_from_another_directory_without_chdir(tmp_path,monkeypatch):
    from streamlit.testing.v1 import AppTest
    directory=tmp_path/'outside project with spaces';directory.mkdir()
    monkeypatch.chdir(directory)
    at=AppTest.from_file(str(ROOT/'app/dashboard.py'),default_timeout=90).run()
    assert not at.exception and Path.cwd()==directory
    options=list(at.sidebar.radio[0].options)
    assert len(options)==6
    for page in options:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception and Path.cwd()==directory
    assert list(directory.iterdir())==[]


def test_report_helpers_write_only_explicit_temp_outputs_and_restore_style(tmp_path):
    import matplotlib.pyplot as plt
    from scripts.fix_paths import fix_document_paths
    from scripts import generate_placeholder_figures as figures
    doc=tmp_path/'specific doc.md';doc.write_text('production-grade democratizes useful text',encoding='utf-8')
    fix_document_paths([doc])
    assert doc.read_text()=='useful text'
    target=tmp_path/'explicit figures'
    # Exercise one genuine placeholder without modifying project figures.
    old=figures.FIGURES
    figures.FIGURES={'fixture.png':'Explicit test placeholder'}
    before=dict(plt.rcParams)
    try:
        assert figures.generate_placeholders(target)==[target/'fixture.png']
        assert (target/'fixture.png').read_bytes().startswith(b'\x89PNG')
        assert figures.generate_placeholders(target)==[]
    finally:figures.FIGURES=old
    assert dict(plt.rcParams)==before
