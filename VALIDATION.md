# Published source validation

Source snapshot: `0d87c84caf5e6338eee8f6e3113d8e87e8834dbc`, based on `682ffca`.

The committed redesign was validated locally with these unchanged maintained cases:

```powershell
& .\scripts\python.ps1 -m pytest -q tests/test_backend_paths.py::test_all_six_app_pages_work_from_another_directory_without_chdir tests/test_prediction_availability.py::test_affected_app_pages_show_unavailable_without_loading_weights_and_manual_trading_works
```

Recorded result: **2 passed in 79.80s**, native exit **0**, no assertion or timeout changes. This is targeted integration coverage, not a new 896-case full-suite result. The original 90-second AppTest timeout remains.

Scope checks confirmed unchanged data/model access, formatting and all nested replay/order callback ASTs. Only `app/dashboard.py`, the added `app/dashboard.css` and `.streamlit/config.toml` implement presentation changes. Original datasets/model artifacts, all 450 historical academic artifacts and pending T05 audit files remained unchanged during that validation. No model training, real strategy evaluation, production activation or financial-rule change occurred.

Computer Use approval timed out; genuine desktop/mobile screenshots and browser visual verification remain unavailable. Wider U01-U03 acceptance is not claimed. Public source packaging adds honest README/data setup guidance and exclusion rules; no restricted datasets or fitted objects are included. The separately permissioned resources and local evidence needed for complete test reproduction are not bundled.
