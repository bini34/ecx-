"""
ECX Coffee Price Prediction & Trading Platform
Machine Learning Model Training, Benchmarking & Evaluation Pipeline
"""

import os
import sys
from pathlib import Path
if __name__ == '__main__' and __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.temporal_split import DEFAULT_CUTOFF
from src.models.temporal_validation import (DEFAULT_DATASET,
    load_training_split as load_temporal_split, production_fit_disabled)
from src.models.evaluation import calculate_metrics
from src.target_preparation import CATEGORICAL_INPUTS, MODEL_INPUT_COLUMNS, select_model_inputs
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
import xgboost as xgb
from src.models.price_reconstruction import reconstruct_prices,fixed_blend_prices

from src.paths import PATHS

DATA_PATH = DEFAULT_DATASET
MODEL_DIR = PATHS.legacy_models
FIG_DIR = PATHS.figures
TAB_DIR = PATHS.tables



def train_and_benchmark():
    print(f"[1/5] Loading feature dataset from {DATA_PATH}...")
    split = load_temporal_split(DATA_PATH)
    train_df, test_df = split.train, split.test
    if train_df.empty or test_df.empty:
        raise ValueError('No eligible training/testing observations under dated split')
    # Keep old benchmark code as a reference for M03/M06; it must not bypass
    # temporal selection or write legacy artifacts during M02.
    production_fit_disabled()
    categorical_cols = list(CATEGORICAL_INPUTS)
    numeric_features = [c for c in MODEL_INPUT_COLUMNS if c not in categorical_cols]
    train_inputs, test_inputs = select_model_inputs(train_df), select_model_inputs(test_df)
    split_date = pd.Timestamp(DEFAULT_CUTOFF)

    # One-Hot Encode Categorical features STRICTLY fitted on training partition
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    encoder.fit(train_inputs[categorical_cols])
    cat_feature_names = encoder.get_feature_names_out(categorical_cols).tolist()

    X_train_cat = pd.DataFrame(encoder.transform(train_inputs[categorical_cols]), columns=cat_feature_names, index=train_df.index)
    X_test_cat = pd.DataFrame(encoder.transform(test_inputs[categorical_cols]), columns=cat_feature_names, index=test_df.index)

    X_train = pd.concat([train_inputs[numeric_features], X_train_cat], axis=1)
    X_test = pd.concat([test_inputs[numeric_features], X_test_cat], axis=1)
    feature_cols = X_train.columns.tolist()

    y_train_price = train_df['target_price_t_plus_1'].values
    y_test_price = test_df['target_price_t_plus_1'].values
    y_train_ratio = train_df['target_price_ratio'].values
    y_curr_test = test_df['closing_price_birr'].values

    print(f"[2/5] Observation-date purged split (assumed after-close receipt):")
    print(f"      Training Set: {X_train.shape[0]:,} records ({train_df['trade_date'].min().strftime('%Y-%m-%d')} to {train_df['trade_date'].max().strftime('%Y-%m-%d')})")
    print(f"      Testing Set:  {X_test.shape[0]:,} records ({test_df['trade_date'].min().strftime('%Y-%m-%d')} to {test_df['trade_date'].max().strftime('%Y-%m-%d')})")
    print(f"      Feature Count: {len(feature_cols)} (Numeric: {len(numeric_features)}, Categorical Encodings: {len(cat_feature_names)})")

    # -------------------------------------------------------------
    # 3. Model Training & Validation
    # -------------------------------------------------------------
    results = []
    predictions = {}

    print("\n[3/5] Training candidate models...")

    # Benchmark 0: next observation equals the current known price.
    print("      Evaluating Naive Persistence Baseline (Next Observation = Current)...")
    pred_naive = y_curr_test
    predictions['Naive Persistence'] = pred_naive
    m_naive = calculate_metrics(y_test_price, pred_naive, y_base=y_curr_test)
    m_naive['Model'] = 'Naive Persistence Baseline (Next Observation = Current)'
    results.append(m_naive)

    # Model 1: Ridge Linear Model (Direct Extrapolation)
    print("      Training Ridge Regression Baseline...")
    ridge = Ridge(alpha=10.0)
    ridge.fit(X_train, y_train_price)
    pred_ridge = reconstruct_prices(ridge.predict(X_test),y_curr_test,'direct_price')
    predictions['Ridge Regression'] = pred_ridge
    m_ridge = calculate_metrics(y_test_price, pred_ridge, y_base=y_curr_test)
    m_ridge['Model'] = 'Ridge Regression (Baseline)'
    results.append(m_ridge)

    # Model 2: Random Forest (Stationary Return Formulation)
    print("      Training Random Forest (Stationary Return)...")
    rf = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train_ratio)
    pred_rf = reconstruct_prices(rf.predict(X_test),y_curr_test,'price_ratio')
    predictions['Random Forest'] = pred_rf
    m_rf = calculate_metrics(y_test_price, pred_rf, y_base=y_curr_test)
    m_rf['Model'] = 'Random Forest Regressor'
    results.append(m_rf)

    # Model 3: XGBoost (Stationary Return Formulation)
    print("      Training XGBoost Regressor (Stationary Return)...")
    xgb_model = xgb.XGBRegressor(n_estimators=120, max_depth=5, learning_rate=0.07, subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1)
    xgb_model.fit(X_train, y_train_ratio)
    pred_xgb = reconstruct_prices(xgb_model.predict(X_test),y_curr_test,'price_ratio')
    predictions['XGBoost'] = pred_xgb
    m_xgb = calculate_metrics(y_test_price, pred_xgb, y_base=y_curr_test)
    m_xgb['Model'] = 'XGBoost Regressor'
    results.append(m_xgb)

    # Model 4: Fixed-weight blend (50% Ridge + 25% RF + 25% XGB)
    print("      Evaluating Fixed-weight blend (50/25/25)...")
    pred_ensemble = fixed_blend_prices(dict(ridge=pred_ridge,random_forest=pred_rf,xgboost=pred_xgb))
    predictions['Fixed-weight blend (50/25/25)'] = pred_ensemble
    m_ens = calculate_metrics(y_test_price, pred_ensemble, y_base=y_curr_test)
    m_ens['Model'] = 'Fixed-weight blend (50/25/25)'
    results.append(m_ens)

    for r in results:
        print(f"      -> {r['Model']:<30}: RMSE={r['RMSE']:>8.2f}, MAE={r['MAE']:>8.2f}, MAPE={r['MAPE (%)']:>6.2f}%, R2={r['R2 Score']:>7.4f}, DirAcc={r['Directional Accuracy (%)']:>6.2f}%")

    # Serialize trained models
    joblib.dump(ridge, os.path.join(MODEL_DIR, "ridge_regression.joblib"))
    joblib.dump(rf, os.path.join(MODEL_DIR, "random_forest.joblib"))
    joblib.dump(xgb_model, os.path.join(MODEL_DIR, "xgboost_model.joblib"))

    # Save feature metadata with fitted encoder
    metadata = {
        'feature_cols': feature_cols,
        'categorical_cols': categorical_cols,
        'numeric_features': numeric_features,
        'encoder': encoder,
        'cat_feature_names': cat_feature_names,
        'split_date': str(split_date)
    }
    joblib.dump(metadata, os.path.join(MODEL_DIR, 'model_metadata.joblib'))

    # Save results table
    results_df = pd.DataFrame(results)[['Model', 'RMSE', 'MAE', 'MAPE (%)', 'R2 Score', 'Directional Accuracy (%)']]
    results_df.to_csv(os.path.join(TAB_DIR, 'table_05_model_comparison.csv'), index=False)
    print(f"\n[4/5] Model benchmark comparison saved to {os.path.join(TAB_DIR, 'table_05_model_comparison.csv')}")

    # -------------------------------------------------------------
    # 4. Actual vs. Predicted Visualizations
    # -------------------------------------------------------------
    print("[5/5] Generating thesis visual plots...")
    test_dates = test_df['trade_date'].values

    # Plot 1: Actual vs Predicted Time-Series Comparison
    plt.figure(figsize=(14, 6))
    
    sample_df = pd.DataFrame({
        'date': test_dates,
        'actual': y_test_price,
        'pred_ridge': pred_ridge,
        'pred_ensemble': pred_ensemble
    }).groupby('date').mean().reset_index()

    plt.plot(sample_df['date'], sample_df['actual'], color='#2C3E50', linewidth=2.2, label='Actual ECX Market Average')
    plt.plot(sample_df['date'], sample_df['pred_ridge'], color='#2980B9', linestyle=':', linewidth=1.8, label='Ridge Regression Forecast')
    plt.plot(sample_df['date'], sample_df['pred_ensemble'], color='#E74C3C', linestyle='--', linewidth=2.0, label='Hybrid Ensemble Forecast')
    
    plt.title('Figure 7: Out-of-Sample Price Forecast vs. Actual ECX Coffee Price (2025 - 2026)', fontsize=13, fontweight='bold', pad=15)
    plt.xlabel('Trade Date', fontsize=11)
    plt.ylabel('Price (ETB / Feresula)', fontsize=11)
    plt.legend(frameon=True, facecolor='white', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'fig07_actual_vs_predicted.png'), dpi=300)
    plt.close()

    # Plot 2: Top Feature Importances (XGBoost)
    importances = pd.Series(xgb_model.feature_importances_, index=feature_cols).sort_values(ascending=False).head(15)
    plt.figure(figsize=(10, 6))
    importances.plot(kind='barh', color='#16A085', edgecolor='black')
    plt.gca().invert_yaxis()
    plt.title('Figure 8: Top 15 Most Influential Predictive Features (XGBoost)', fontsize=13, fontweight='bold', pad=15)
    plt.xlabel('Feature Importance (Gain)', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'fig08_feature_importance.png'), dpi=300)
    plt.close()

    print("\nModel Training and Evaluation Pipeline Completed Successfully!")
    return results_df


if __name__ == '__main__':
    train_and_benchmark()
