"""
ECX Coffee Price Prediction & Trading Platform
Exploratory Data Analysis (EDA) & Thesis Visualizations Generator
"""

# Direct CLI startup only; normal imports never mutate sys.path.
if __name__ == '__main__' and __package__ in (None, ''):
    import sys
    from pathlib import Path as _BootstrapPath
    sys.path.insert(0,str(_BootstrapPath(__file__).resolve().parents[1]))

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.paths import PATHS,require_file,resolve_path

DATA_PATH=PATHS.legacy_cleaned
FIG_DIR=PATHS.figures
TAB_DIR=PATHS.tables


def generate_eda_reports(data_path=None,*,figure_dir=None,table_dir=None):
    data_path=require_file(data_path,default=DATA_PATH)
    fig_dir=resolve_path(figure_dir,default=FIG_DIR)
    tab_dir=resolve_path(table_dir,default=TAB_DIR)
    fig_dir.mkdir(parents=True,exist_ok=True)
    tab_dir.mkdir(parents=True,exist_ok=True)
    with plt.style.context('seaborn-v0_8-whitegrid'), plt.rc_context({'font.sans-serif':'Arial','font.family':'sans-serif','figure.dpi':300}):
        print(f"Loading cleaned dataset from {data_path}...")
        df = pd.read_csv(data_path)
        df['trade_date'] = pd.to_datetime(df['trade_date'])

        # -------------------------------------------------------------
        # 1. Summary Statistics Table for Thesis Chapter 3 & 4
        # -------------------------------------------------------------
        print("Generating statistical tables...")
        overall_summary = df[['closing_price_birr', 'price_birr_per_kg', 'volume_ton', 'volume_feresula', 'trade_value_birr']].describe().T
        overall_summary.to_csv(os.path.join(tab_dir, 'table_01_summary_statistics.csv'))

        yearly_summary = df.groupby('year').agg(
            trade_count=('symbol', 'count'),
            avg_price=('closing_price_birr', 'mean'),
            median_price=('closing_price_birr', 'median'),
            std_price=('closing_price_birr', 'std'),
            total_volume_tons=('volume_ton', 'sum'),
            total_value_million_birr=('trade_value_birr', lambda x: x.sum() / 1e6)
        ).reset_index()
        yearly_summary.to_csv(os.path.join(tab_dir, 'table_02_yearly_market_dynamics.csv'), index=False)

        origin_summary = df.groupby('origin').agg(
            trade_count=('symbol', 'count'),
            avg_price=('closing_price_birr', 'mean'),
            avg_volume_ton=('volume_ton', 'mean'),
            total_tonnage=('volume_ton', 'sum')
        ).sort_values(by='trade_count', ascending=False).reset_index()
        origin_summary.to_csv(os.path.join(tab_dir, 'table_03_origin_performance.csv'), index=False)

        grade_summary = df.groupby('grade').agg(
            trade_count=('symbol', 'count'),
            avg_price=('closing_price_birr', 'mean'),
            median_price=('closing_price_birr', 'median'),
            std_price=('closing_price_birr', 'std')
        ).reset_index()
        grade_summary.to_csv(os.path.join(tab_dir, 'table_04_grade_price_premiums.csv'), index=False)

        # -------------------------------------------------------------
        # 2. Figure 1: ECX Coffee Price Evolution (2021 - 2026)
        # -------------------------------------------------------------
        print("Generating Figure 1: Historical Price Trajectory...")
        daily_avg = df.groupby('trade_date')['closing_price_birr'].mean().reset_index()
        daily_avg['rolling_30d'] = daily_avg['closing_price_birr'].rolling(30, min_periods=5).mean()

        plt.figure(figsize=(12, 6))
        plt.plot(daily_avg['trade_date'], daily_avg['closing_price_birr'], alpha=0.35, color='#4A90E2', label='Daily Market Average')
        plt.plot(daily_avg['trade_date'], daily_avg['rolling_30d'], color='#D0021B', linewidth=2.2, label='30-Day Moving Average')
    
        # Highlight July 2024 Macroeconomic FX Liberalization Event
        plt.axvline(pd.to_datetime('2024-07-29'), color='#50E3C2', linestyle='--', linewidth=1.8, label='July 2024 FX Liberalization Event')
    
        plt.title('Figure 1: ECX Coffee Daily Closing Price Trend (2021 - 2026)\n[Unit: ETB per Feresula (17 kg)]', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Trade Date', fontsize=12)
        plt.ylabel('Closing Price (ETB / Feresula)', fontsize=12)
        plt.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, 'fig01_ecx_coffee_price_trend.png'), dpi=300)
        plt.close()

        # -------------------------------------------------------------
        # 3. Figure 2: Price Trajectories by Major Origins
        # -------------------------------------------------------------
        print("Generating Figure 2: Price Comparison by Major Origins...")
        major_origins = ['Sidama', 'Yirgachefe', 'Jimma', 'Guji', 'Wellega', 'Addis Ababa']
        df_major = df[df['origin'].isin(major_origins)]
    
        monthly_origin = df_major.groupby([pd.Grouper(key='trade_date', freq='M'), 'origin'])['closing_price_birr'].mean().reset_index()

        plt.figure(figsize=(13, 6.5))
        palette = sns.color_palette("tab10", len(major_origins))
        sns.lineplot(data=monthly_origin, x='trade_date', y='closing_price_birr', hue='origin', linewidth=2, palette=palette)
    
        plt.title('Figure 2: Price Dynamics Across Major Ethiopian Coffee Origins (2021 - 2026)', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Year', fontsize=12)
        plt.ylabel('Monthly Average Price (ETB / Feresula)', fontsize=12)
        plt.legend(title='Coffee Origin', frameon=True, fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, 'fig02_price_by_origin.png'), dpi=300)
        plt.close()

        # -------------------------------------------------------------
        # 4. Figure 3: Washed vs. Unwashed Processing Price Premium
        # -------------------------------------------------------------
        print("Generating Figure 3: Washed vs Unwashed Comparison...")
        plt.figure(figsize=(10, 5.5))
        sns.boxplot(
            data=df[df['processing_type'].isin(['Washed', 'Unwashed'])],
            x='year', y='closing_price_birr', hue='processing_type',
            palette={'Washed': '#2ECC71', 'Unwashed': '#E67E22'},
            boxprops=dict(alpha=0.85)
        )
        plt.title('Figure 3: Annual Price Distributions: Washed vs. Unwashed Coffee', fontsize=13, fontweight='bold', pad=15)
        plt.xlabel('Calendar Year', fontsize=11)
        plt.ylabel('Closing Price (ETB / Feresula)', fontsize=11)
        plt.legend(title='Processing Method', frameon=True)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, 'fig03_washed_vs_unwashed.png'), dpi=300)
        plt.close()

        # -------------------------------------------------------------
        # 5. Figure 4: Quality Grade Price Hierarchy
        # -------------------------------------------------------------
        print("Generating Figure 4: Price by Quality Grade...")
        plt.figure(figsize=(11, 5.5))
        grade_order = ['1', '2', '3', '4', '5']
        df_grades = df[df['grade'].isin(grade_order)]
    
        sns.barplot(
            data=df_grades,
            x='grade', y='closing_price_birr', order=grade_order,
            palette='Blues_r', edgecolor='black', alpha=0.9, errorbar='ci'
        )
        plt.title('Figure 4: Average ECX Coffee Price by Quality Grade (Grades 1 to 5)', fontsize=13, fontweight='bold', pad=15)
        plt.xlabel('Coffee Grade (1 = Highest / Specialty, 5 = Lower Commercial)', fontsize=11)
        plt.ylabel('Mean Price (ETB / Feresula)', fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, 'fig04_price_by_grade.png'), dpi=300)
        plt.close()

        # -------------------------------------------------------------
        # 6. Figure 5: Warehouse Trade Volume Share
        # -------------------------------------------------------------
        print("Generating Figure 5: Warehouse Trade Distribution...")
        warehouse_vol = df.groupby('warehouse')['volume_ton'].sum().sort_values(ascending=False).head(10)
    
        plt.figure(figsize=(10, 5.5))
        warehouse_vol.plot(kind='barh', color='#34495E', edgecolor='black', alpha=0.85)
        plt.gca().invert_yaxis()
        plt.title('Figure 5: Total Traded Volume by Top 10 ECX Warehouses (Tons)', fontsize=13, fontweight='bold', pad=15)
        plt.xlabel('Total Traded Volume (Metric Tons)', fontsize=11)
        plt.ylabel('ECX Warehouse Location', fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, 'fig05_warehouse_volume.png'), dpi=300)
        plt.close()

        # -------------------------------------------------------------
        # 7. Figure 6: Seasonality & Harvest Cycle Effect
        # -------------------------------------------------------------
        print("Generating Figure 6: Monthly Seasonal Patterns...")
        monthly_stats = df.groupby('month').agg(
            avg_price=('closing_price_birr', 'mean'),
            total_vol=('volume_ton', 'sum')
        ).reset_index()

        fig, ax1 = plt.subplots(figsize=(11, 5.5))

        color = '#2980B9'
        ax1.set_xlabel('Month of Year (1 = Jan, 12 = Dec)', fontsize=11)
        ax1.set_ylabel('Average Price (ETB / Feresula)', color=color, fontsize=11)
        line1 = ax1.plot(monthly_stats['month'], monthly_stats['avg_price'], color=color, marker='o', linewidth=2.5, label='Avg Price')
        ax1.tick_params(axis='y', labelcolor=color)

        ax2 = ax1.twinx()
        color = '#27AE60'
        ax2.set_ylabel('Total Volume Traded (Tons)', color=color, fontsize=11)
        bar1 = ax2.bar(monthly_stats['month'], monthly_stats['total_vol'], color=color, alpha=0.3, width=0.5, label='Traded Volume')
        ax2.tick_params(axis='y', labelcolor=color)

        plt.title('Figure 6: Coffee Price vs. Trade Volume Seasonality by Calendar Month', fontsize=13, fontweight='bold', pad=15)
        fig.tight_layout()
        plt.savefig(os.path.join(fig_dir, 'fig06_seasonality_analysis.png'), dpi=300)
        plt.close()

        print(f"\nAll EDA Figures saved to: {fig_dir}")
        print(f"All Summary Tables saved to: {tab_dir}")


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=str)
    parser.add_argument('--figure-dir',type=str)
    parser.add_argument('--table-dir',type=str)
    args=parser.parse_args()
    generate_eda_reports(args.input,figure_dir=args.figure_dir,table_dir=args.table_dir)
