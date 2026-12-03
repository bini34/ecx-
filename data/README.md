# Required external data

No raw or record-level derived datasets are distributed with this public source snapshot. Redistribution permission and original-file authentication are unverified. The owner reports ECX supply; that statement is not independent provenance evidence.

The historical snapshot has 14,571 source rows (2021-01-01 through 2026-09-07). Approved daily aggregation preserves all source contributions, producing 14,565 observations over 556 symbol/warehouse/production-year instruments. Observation identity additionally includes trade date. No confirmed erroneous transaction is silently removed. The model allowlist contains 51 causal inputs under an after-close/all-records-received assumption.

For a separately authorized local installation, restore:

- `data/processed/ecx_coffee_cleaned.csv` and, where used, `ecx_coffee_features.csv` for legacy descriptive history.
- The complete 28-file `data/processed/versions/ecx-d06-v1/` dataset version, including its manifest, for exact-cohort replay and backtest preparation.
- Authorized raw input only if using dataset generation; do not overwrite immutable versions.
- Referenced local validation fixtures when executing the complete retained test suite.

The source workbook aliases share SHA-256 `44fcc0961c46255bfd8c06ab71b966b631c8d6269376bb9e03f1e50897be3641`. Approved D06 manifest SHA-256 is `1c7751ddb828bab33b0cbce86554fdb8c905195a213c10701697395d1eaa8e2f`.

Source receipt/publication clocks, revisions, source unit documentation and redistribution rights remain unknown. Do not invent prices, fill unknown prices with zero, substitute instruments, or represent historical reported volume as guaranteed executable liquidity. Model candidates and saved predictions are intentionally omitted. Checksums establish integrity against an approved reference, not authenticity or permission.
