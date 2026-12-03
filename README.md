# ECX Coffee Market Research Platform

A Streamlit application for historical coffee-market analysis, forecast availability and auditable paper trading. The redesigned interface uses a dark emerald/ivory palette, compact navigation, clear KPI panels and responsive styling across six pages.

## Current scope

- Market overview and origin/quality analysis.
- Stored price history and explicit forecast-unavailable states.
- Exact-instrument historical paper-trading replay and full-precision accounting.
- Causal strategy-data preparation; real strategy evaluation remains deferred to T06.
- Academic project guide and shared model/data contracts.

No production model is activated, no ML serving default is recommended, and no live exchange trading or hosted deployment is provided. T05 policy changes remain unapproved. Current project completion is 82.39% provisional, not 100%.

## Source-only publication

This repository is a clean source snapshot of local commit `0d87c84caf5e6338eee8f6e3113d8e87e8834dbc`, containing the dashboard redesign based on checkpoint `682ffca`. Local unrelated merge conflicts are not published. Original local Git history, academic archives, private configuration, datasets, row-level predictions and fitted model artifacts are excluded.

The supplied workbook is owner-reported as obtained from ECX. Independent authentication, acquisition documentation and redistribution permission are unavailable. Do not treat it as an authenticated official download or a licensed public dataset. Required data must be obtained separately with appropriate permission. No synthetic replacement data or fabricated forecasts are supplied.

## Local setup (Windows, verified Python 3.12.10 / 64 bit)

```powershell
py -3.12 -m venv .venv
& .\scripts\python.ps1 -m pip install -r requirements-dev.txt -c requirements.lock.txt
& .\scripts\python.ps1 -m streamlit run app/dashboard.py
```

Open http://localhost:8501. This is a local address, not a deployed website.

Before launch, restore authorized legacy historical CSV inputs under `data/processed/` and the intact manifest-backed corrected version under `data/processed/versions/ecx-d06-v1/`. See `data/README.md`. Without these resources, this source-only snapshot is not a self-contained runnable demonstration. Do not load untrusted joblib/pickle artifacts or activate synthetic models.

## Validation

Two existing UI integration cases passed in 79.80 seconds with unchanged assertions and 90-second AppTest timeouts. They cover all six pages, unavailable models, manual order execution, the final scorecard and backtest preparation. See `VALIDATION.md`. Desktop/mobile browser visual review remains unverified because Computer Use approval timed out.

The previous complete 896-passing-test result predates the redesign; it is not presented as a new full-suite run. To run the full maintained suite after restoring its authorized data and referenced local validation fixtures:

```powershell
& .\scripts\python.ps1 -m pytest -q
```

Dependencies are pinned in `requirements.lock.txt`. Original SRS/design documents describe intended requirements; consult TASKS.md and PROJECT_REVIEW.md for implemented versus incomplete scope. No statistical superiority or corrected T06 trading profitability is claimed.
