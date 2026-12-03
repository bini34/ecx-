"""
Raw-Price Target vs. Stationary Ratio-Target Comparison
Demonstrates why tree-based models (Random Forest, XGBoost) trained on raw
nominal prices fail to extrapolate above the 2021-2024 training ceiling during
the 2025-2026 out-of-sample test partition, and quantifies the improvement
from formulating a stationary ratio target (P_{t+1} / P_t).
Run from repo root: python scripts/raw_vs_ratio_target_comparison.py
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
import xgboost as xgb

from pathlib import Path
if __name__ == '__main__' and __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.paths import PATHS,require_file,resolve_path
DATA_PATH=PATHS.approved_dataset
from src.models.evaluation import calculate_metrics
from src.models.price_reconstruction import reconstruct_prices

from src.models.temporal_split import DEFAULT_CUTOFF
from src.models.temporal_validation import load_training_split as load_temporal_split, production_fit_disabled
from src.target_preparation import CATEGORICAL_INPUTS, MODEL_INPUT_COLUMNS, select_model_inputs

def main(data_path=None):
    split = load_temporal_split(resolve_path(data_path,default=DATA_PATH))
    train_df, test_df = split.train, split.test
    if train_df.empty or test_df.empty:
        raise ValueError('No eligible training/testing observations under dated split')
    production_fit_disabled()  # No unvalidated ablation or legacy artifact writes.
    categorical_cols = list(CATEGORICAL_INPUTS)
    numeric_features = [c for c in MODEL_INPUT_COLUMNS if c not in categorical_cols]
    train_inputs, test_inputs = select_model_inputs(train_df), select_model_inputs(test_df)
    split_date = pd.Timestamp(DEFAULT_CUTOFF)

    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    encoder.fit(train_inputs[categorical_cols])
    cat_cols_out = encoder.get_feature_names_out(categorical_cols).tolist()

    X_train = pd.concat([
        train_inputs[numeric_features],
        pd.DataFrame(encoder.transform(train_inputs[categorical_cols]), columns=cat_cols_out, index=train_df.index)
    ], axis=1)
    X_test = pd.concat([
        test_inputs[numeric_features],
        pd.DataFrame(encoder.transform(test_inputs[categorical_cols]), columns=cat_cols_out, index=test_df.index)
    ], axis=1)

    y_train_price = train_df['target_price_t_plus_1'].values
    y_test_price = test_df['target_price_t_plus_1'].values
    y_train_ratio = train_df['target_price_ratio'].values
    y_curr_test = test_df['closing_price_birr'].values

    rows = []

    # 1. Random Forest: Raw Price vs Ratio Target
    rf_raw = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
    rf_raw.fit(X_train, y_train_price)
    m_rf_raw = calculate_metrics(y_test_price, reconstruct_prices(rf_raw.predict(X_test),y_curr_test,'direct_price'), y_base=y_curr_test)
    m_rf_raw['Model'] = 'Random Forest (Raw Price Target)'
    rows.append(m_rf_raw)

    rf_ratio = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
    rf_ratio.fit(X_train, y_train_ratio)
    m_rf_ratio = calculate_metrics(y_test_price, reconstruct_prices(rf_ratio.predict(X_test),y_curr_test,'price_ratio'), y_base=y_curr_test)
    m_rf_ratio['Model'] = 'Random Forest (Ratio Target Pt+1/Pt)'
    rows.append(m_rf_ratio)

    # 2. XGBoost: Raw Price vs Ratio Target
    xgb_raw = xgb.XGBRegressor(n_estimators=120, max_depth=5, learning_rate=0.07,
                               subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1)
    xgb_raw.fit(X_train, y_train_price)
    m_xgb_raw = calculate_metrics(y_test_price, reconstruct_prices(xgb_raw.predict(X_test),y_curr_test,'direct_price'), y_base=y_curr_test)
    m_xgb_raw['Model'] = 'XGBoost (Raw Price Target)'
    rows.append(m_xgb_raw)

    xgb_ratio = xgb.XGBRegressor(n_estimators=120, max_depth=5, learning_rate=0.07,
                                 subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1)
    xgb_ratio.fit(X_train, y_train_ratio)
    m_xgb_ratio = calculate_metrics(y_test_price, reconstruct_prices(xgb_ratio.predict(X_test),y_curr_test,'price_ratio'), y_base=y_curr_test)
    m_xgb_ratio['Model'] = 'XGBoost (Ratio Target Pt+1/Pt)'
    rows.append(m_xgb_ratio)

    res_df = pd.DataFrame(rows)[['Model', 'RMSE', 'MAE', 'MAPE (%)', 'R2 Score', 'Directional Accuracy (%)']]
    print(f"\n=== Raw Price vs. Ratio Target (dated OOS, N={len(test_df):,}) ===")
    print(res_df.to_string(index=False))

    out_path = PATHS.tables/'raw_vs_ratio_target_comparison.csv'
    res_df.to_csv(out_path, index=False)
    print(f"\nSaved comparison table to: {out_path}")

if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path)
    main(parser.parse_args().input)
