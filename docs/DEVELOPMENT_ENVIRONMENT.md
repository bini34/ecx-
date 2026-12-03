# Development and test environment (R01)

The supported reproduction target for the R01 lock is **64-bit CPython 3.12 on
Windows**. The setup was created with CPython 3.12.10. Python 3.13, Linux, and macOS
are not validated by this checkpoint. The dependency constraints are a version
lock, not a wheel archive or a cryptographic supply-chain lock.

## Create an isolated environment

Run from the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
& .\scripts\python.ps1 -m pip install -r requirements-dev.txt -c requirements.lock.txt
& .\scripts\python.ps1 --version
& .\scripts\python.ps1 -m pip check
& .\scripts\python.ps1 scripts/check_environment.py
& .\scripts\python.ps1 -m pytest -q
& .\scripts\python.ps1 -m streamlit run app/dashboard.py
```

If `py` is unavailable, replace the first command with your installed Python's
absolute path, for example:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
```

All following commands deliberately select the local interpreter. The launcher
resolves the Windows short path of this same `.venv` to avoid a reproduced native
PyArrow DLL path-length failure in the 198-character project directory. It
forwards arguments and exit codes, and changes neither the working directory nor
global PATH. No administrator installation or activation-policy change is needed.
If local PowerShell policy prevents running a script, inspect it first, then run
it with `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/python.ps1 ...`;
this applies only to that new PowerShell process.

On a short checkout path, the ordinary `.venv\Scripts\python.exe` commands work
directly. For plain `python` commands in the current PowerShell session, use:

```powershell
$ecxEnv = (& .\scripts\python.ps1 -c "import sys; print(sys.prefix)").Trim()
$env:Path = "$ecxEnv\Scripts;$env:Path"
python --version
python -m pytest -q
```

This PATH change lasts only for the current process; close the shell to discard
it. Do not hardcode the short alias from another computer. The ordinary
`Activate.ps1` was also tested here and re-expanded the long environment path,
reproducing the DLL failure. Use the launcher or the session-only PATH above
in this checkout instead of ordinary activation.
If the filesystem has no short aliases and the launcher reports a long path,
use a shorter checkout path and recreate the environment there. That alternative
has not been needed or tested here.

For runtime-only installation, use `-r requirements.txt -c requirements.lock.txt`.
The smoke-check script also imports pytest, so it is a development check and
requires `requirements-dev.txt`. Constraints alone do not install packages.
Use the constraints on every install; omitting them permits unverified versions.
`pip` is bootstrapped by the selected interpreter and recorded separately from
the application lock.

## Why these compatibility constraints exist

The stored encoder, Ridge and Random Forest artifacts identify scikit-learn
1.8.0. The XGBoost artifact identifies 3.4.1. Matching those versions avoids
accepting pickle-version warnings as proof of compatibility. The project still
uses pandas 2-era APIs, including the `M` resampling alias in EDA, so the verified
environment retains pandas 2 rather than changing data-processing behavior.
Streamlit and plotting versions must also support the existing dashboard's APIs.

The checker imports every direct runtime/test dependency, loads metadata and all
three trusted model files, constructs the metadata-aligned feature matrix from
five existing records, and requires finite prediction outputs. It treats sklearn
version mismatch warnings as failures. It does not call `.fit()`, overwrite
artifacts, regenerate CSVs/figures, or estimate forecasting/trading performance.
Do not load joblib files received from an untrusted source.

## Environment troubleshooting

- A WindowsApps `python.exe` alias is not sufficient evidence that Python is
  usable. Select the installed interpreter or `.venv\Scripts\python.exe`.
- In this Codex session, the filesystem sandbox hides the installed Python path.
  The virtual environment also needs its base interpreter, so executing it
  requires approved access outside that sandbox. The installed interpreter is
  present; do not reinstall Python merely because a sandboxed launch fails.
- A moved/copied virtual environment can refer to a missing base installation.
  Recreate `.venv` with the documented interpreter and reinstall from the lock;
  do not commit or distribute `.venv`.
- Windows `LongPathsEnabled=1` alone did not prevent the native PyArrow DLL
  failure. The short-path launcher successfully imported the same installed
  PyArrow; replacing application code or downgrading scientific models was not
  necessary to resolve that loader error.
- Install failures should be resolved inside the virtual environment. Do not
  modify global packages or retrain models to hide a compatibility failure.
- The existing suite's AppTest executes only the initial dashboard page. A green
  suite does not establish all-page coverage, clean ML methodology, or correct
  trading risk metrics; those remain separate roadmap tasks.

## Refreshing the lock deliberately

Start with a new isolated environment, install the direct requirements with
explicit candidate constraints, run `pip check`, the compatibility checker, and
the existing test suite, then review `pip freeze` differences before replacing
the lock. Keep sklearn/XGBoost aligned with trusted artifact metadata unless a
separately authorized artifact migration is performed. Do not regenerate model
weights as part of environment maintenance.

Validation evidence for this checkpoint is stored under
`reports/validation/R01/`. The roadmap records acceptance status and remaining
limitations.
