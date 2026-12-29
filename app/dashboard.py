"""
Machine Learning-Based Coffee Price Prediction and Trading Simulation Platform for ECX
Interactive Web Platform & Research Dashboard
"""

import sys
from pathlib import Path as _Path

_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if __name__ == '__main__' and __package__ in (None, '') and _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
import os
import json
from html import escape

import pandas as pd
import numpy as np
from src.models.prediction_availability import no_production_models
from src.models.inference import forecast_observation,FIXED_BLEND_ID
from src.paths import PATHS
from src.contracts import DatasetReference
from src.data_access import LEGACY_CLEANED,LEGACY_FEATURES,load_legacy_history,symbol_window
from src.simulation.validation import number, timestamp
from src.simulation.backtest_data import BacktestSource,BacktestDataError
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


# Palette shared with the stylesheet (espresso, gold, cream, coffee-leaf teal)
GOLD, GOLD2, CREAM, CARAMEL, TEAL, SAGE, LILAC, ROSE = (
    '#D4A24C', '#F0C674', '#E6D9C3', '#C4703A', '#4FBFA5', '#8DBF8B', '#B69CD9', '#E59A8C')
MUTED, NEUTRAL = '#8A7B6A', '#9C8F80'
UP_COLOR = "#6FBF73"
DOWN_COLOR = "#E06C5A"
SERIES = [GOLD, TEAL, CARAMEL, LILAC, SAGE, CREAM, ROSE]
COFFEE_SCALE = ['#9C7A55', '#B98A5A', CARAMEL, GOLD, GOLD2]

PAGE_ICONS = {
    "📊 Market Overview & KPIs": ("monitoring", "Market overview"),
    "🗺️ Origin & Quality Deep Dive": ("public", "Origin & quality"),
    "🔮 ML Price Prediction Engine": ("query_stats", "Price prediction"),
    "💼 Simulated Trading Cockpit": ("account_balance_wallet", "Trading replay"),
    "📈 Quantitative Strategy Backtesting": ("ssid_chart", "Strategy backtesting"),
    "🎓 Academic Thesis Guide & Team": ("auto_stories", "About the project"),
}

CUP_SVG = ('<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="#F0C674" stroke-width="1.7" '
           'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
           '<path d="M4 9h12v5a5 5 0 0 1-5 5H9a5 5 0 0 1-5-5V9z"/><path d="M16 10h1.5a2.5 2.5 0 0 1 0 5H16"/>'
           '<path d="M8 2.5c0 1 1 1.5 1 2.5s-1 1.5-1 2.5"/><path d="M12 2.5c0 1 1 1.5 1 2.5s-1 1.5-1 2.5"/></svg>')

FIG_DIR = PATHS.figures
TAB_DIR = PATHS.tables


def format_compact_etb(value: float, signed: bool = False) -> str:
    """Format ETB currency compactly so KPI cards never truncate."""
    sign = ("+" if value > 0 else ("-" if value < 0 else "")) if signed else ("-" if value < 0 else "")
    abs_val = abs(float(value))
    if abs_val >= 1e9:
        num = f"{abs_val / 1e9:.1f}B" if abs_val >= 10e9 else f"{abs_val / 1e9:.2f}B"
    elif abs_val >= 1e6:
        num = f"{abs_val / 1e6:.2f}M"
    elif abs_val >= 1e3:
        num = f"{abs_val / 1e3:.1f}k"
    else:
        num = f"{abs_val:,.0f}"
    return f"{sign}{num} ETB"


def format_compact_tons(value: float) -> str:
    """Format tonnage compactly (e.g. 298.7k t, 233k t)."""
    abs_val = abs(float(value))
    sign = "-" if value < 0 else ""
    if abs_val >= 1e6:
        return f"{sign}{abs_val / 1e6:.2f}M t"
    if abs_val >= 100e3:
        return f"{sign}{abs_val / 1e3:.0f}k t"
    if abs_val >= 1e3:
        return f"{sign}{abs_val / 1e3:.1f}k t"
    return f"{sign}{abs_val:,.1f} t"


def apply_dark_plotly_layout(fig: go.Figure) -> go.Figure:
    """Apply workspace styling without changing the plotted observations."""
    soft = 'rgba(243,234,217,0.06)'
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", color=CREAM, size=12),
        colorway=SERIES,
        hoverlabel=dict(bgcolor="#231A13", bordercolor=GOLD, font=dict(color=CREAM, size=12)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font_size=11),
    )
    fig.update_xaxes(gridcolor=soft, zerolinecolor=soft, showline=False, tickfont=dict(color=MUTED),
                     automargin=True, showspikes=True, spikemode='across', spikesnap='cursor',
                     spikethickness=1, spikedash='dot', spikecolor='rgba(240,198,116,0.55)')
    fig.update_yaxes(gridcolor=soft, zerolinecolor=soft, showline=False, tickfont=dict(color=MUTED), automargin=True)
    try:  # rounded bar corners (plotly >= 5.19)
        fig.update_traces(selector=dict(type='bar'), marker_cornerradius=4)
    except ValueError:
        pass
    return fig


def render_workspace_header(page, data):
    """Presentation-only header. Escape dataset-derived text before HTML output."""
    pages = {
        "📊 Market Overview & KPIs": ("Market overview", "Coffee market overview",
            "Explore historical prices, traded volume and coffee quality across the supplied ECX snapshot."),
        "🗺️ Origin & Quality Deep Dive": ("Origin & quality", "Origins, grades & price patterns",
            "Compare regional price patterns, quality grades and the warehouses behind the observations."),
        "🔮 ML Price Prediction Engine": ("Price prediction", "Price history & forecasts",
            "Review stored price history and forecast availability. Unavailable models remain explicitly identified."),
        "💼 Simulated Trading Cockpit": ("Trading replay", "Your paper trading desk",
            "Step through historical observations, place simulated orders and follow your portfolio and ledger."),
        "📈 Quantitative Strategy Backtesting": ("Strategy backtesting", "Strategy research & preparation",
            "Check the prepared price data for each exact coffee contract before strategies are run on it."),
        "🎓 Academic Thesis Guide & Team": ("Academic guide", "The research behind the platform",
            "Explore the project structure, thesis outline and historical research materials."),
    }
    accents = {"Market overview": "market", "Origin & quality": "price patterns", "Price prediction": "forecasts",
               "Trading replay": "paper trading", "Strategy backtesting": "Strategy",
               "Academic guide": "research"}
    section, title, description = pages[page]
    title_html = escape(title)
    accent = accents.get(section)
    if accent and accent in title:
        title_html = title_html.replace(escape(accent), f"<em>{escape(accent)}</em>", 1)
    last_date = data['trade_date'].max()
    date_label = last_date.strftime('%d %b %Y') if pd.notna(last_date) else 'Date unavailable'
    st.markdown(f"""
        <header class="ecx-workspace">
            <div class="ecx-utility">
                <span class="ecx-snapshot">Historical data through {escape(date_label)}</span>
            </div>
            <span class="ecx-eyebrow">ECX coffee · {escape(section)}</span>
            <h1>{title_html}</h1>
            <p>{escape(description)}</p>
        </header>
    """, unsafe_allow_html=True)


# Data & Model Caching
# -------------------------------------------------------------
@st.cache_data
def load_cleaned_data(path=None):
    if path is not None:
        return load_legacy_history(DatasetReference(path,'legacy'))
    reference=LEGACY_CLEANED if LEGACY_CLEANED.path.is_file() else LEGACY_FEATURES
    return load_legacy_history(reference)


@st.cache_data
def load_feature_data(path=None):
    if path is not None:
        return load_legacy_history(DatasetReference(path,'legacy'))
    return load_legacy_history(LEGACY_FEATURES) if LEGACY_FEATURES.path.is_file() else None


@st.cache_resource
def load_models():
    """P01 gate: legacy weights cannot establish a compatible trusted forecast.

    Explicit production-store/trust wiring remains P02/B02/M06 work.
    """
    return no_production_models()


@st.cache_data
def get_cached_replay_window(target_symbol: str, start_date: str) -> pd.DataFrame:
    """Exact D06 cohort, unknown observations and full causal warm-up retained."""
    return get_backtest_source().replay_window(target_symbol,start_date)


@st.cache_resource
def get_backtest_source():
    """One caller-owned immutable verified D06 snapshot; no model activation."""
    return BacktestSource.from_d06()


# Default contract for the trading pages: the one used for the strategy results in the report,
# chosen because it has a long, continuous price history. Falls back to the first option.
DEFAULT_INSTRUMENT = '["LUBPAA5","Addis Ababa (Saris)",2017]'


def default_instrument_index(options):
    return options.index(DEFAULT_INSTRUMENT) if DEFAULT_INSTRUMENT in options else 0


def backtest_instrument_options():
    source=get_backtest_source();inventory=source.instruments()
    # Metadata ordering only: no future liquidity/performance ranking.
    return inventory.sort_values(['symbol','warehouse','production_year']).instrument_id.tolist()


@st.cache_data
def get_cached_backtest(target_symbol: str, initial_capital: float, start_date: str) -> dict:
    """Read-only preparation; real ECX strategy evaluations remain T06."""
    from src.simulation.trading_engine import backtest_strategies
    return backtest_strategies(
        get_backtest_source(),
        target_symbol=target_symbol,
        initial_capital=initial_capital,
        start_date=start_date,
    )


# -------------------------------------------------------------
def main():
    # Configure Streamlit Page
    st.set_page_config(
        page_title="ECX Coffee Price Prediction & Trading Platform",
        page_icon="☕",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    stylesheet = _Path(__file__).with_name('dashboard.css').read_text(encoding='utf-8')
    st.markdown(f"<style>{stylesheet}</style>", unsafe_allow_html=True)

    # -------------------------------------------------------------
    # Main Application Header
    # -------------------------------------------------------------
    df = load_cleaned_data()
    models, model_availability = load_models()

    # Sidebar
    st.sidebar.markdown("""
        <div class="brand"><div class="brand-mark">""" + CUP_SVG + """</div><div>
            <div class="brand-name">ECX <b>Coffee</b></div>
            <div class="brand-tag">Analyze · Predict · Trade</div></div></div>
        <div class="nav-label">Navigate</div>
    """, unsafe_allow_html=True)
    active_tab = st.sidebar.radio(
        "Select Platform Module:",
        [
            "📊 Market Overview & KPIs",
            "🗺️ Origin & Quality Deep Dive",
            "🔮 ML Price Prediction Engine",
            "💼 Simulated Trading Cockpit",
            "📈 Quantitative Strategy Backtesting",
            "🎓 Academic Thesis Guide & Team"
        ],
        format_func=lambda k: f":material/{PAGE_ICONS[k][0]}: &nbsp;{PAGE_ICONS[k][1]}",
        label_visibility="collapsed",
    )

    st.sidebar.markdown(f"""
        <div class="side-facts">
            <b>Market</b> ECX local coffee<br>
            <b>Records</b> {len(df):,} · {df['symbol'].nunique():,} symbols<br>
            <b>Unit</b> ETB per feresula (17 kg)<br>
            <b>Mode</b> Paper trading only
        </div>
    """, unsafe_allow_html=True)
    render_workspace_header(active_tab, df)


    # =============================================================
    # MODULE 1: MARKET OVERVIEW & KPIS
    # =============================================================
    if active_tab == "📊 Market Overview & KPIs":
        # Top Metrics
        total_volume_tons = df['volume_ton'].sum()
        total_value_birr = df['trade_value_birr'].sum()
        latest_date = df['trade_date'].max()
        latest_avg_price = df[df['trade_date'] == latest_date]['closing_price_birr'].mean()
        base_price = df[df['trade_date'] == df['trade_date'].min()]['closing_price_birr'].mean()
        price_change_total = ((latest_avg_price - base_price) / base_price) * 100

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric(
                label="Total Traded Volume",
                value=format_compact_tons(total_volume_tons),
                help=f"Exact volume: {total_volume_tons:,.1f} Metric Tons (2021-2026)"
            )
        with col2:
            st.metric(
                label="Total Traded Value",
                value=format_compact_etb(total_value_birr),
                help=f"Aggregate market turnover: {total_value_birr:,.0f} ETB"
            )
        with col3:
            st.metric(
                label="Latest Avg Price (ETB/Fer)",
                value=f"{latest_avg_price:,.0f} ETB",
                delta=f"{price_change_total:+,.1f}% since 2021",
                help="Latest daily average closing price in ETB per 17 kg Feresula"
            )
        with col4:
            st.metric(
                label="Coffee Symbols",
                value=f"{df['symbol'].nunique():,}",
                help="Number of distinct ECX coffee commodity symbols traded"
            )

        st.markdown("---")

        # Interactive Market Price Trend
        st.markdown("### Market price & traded volume")
        st.caption("Historical observed-date averages and moving averages · price in ETB per feresula")
        daily_mkt = df.groupby('trade_date').agg(
            avg_price=('closing_price_birr', 'mean'),
            total_vol=('volume_ton', 'sum')
        ).reset_index()
        daily_mkt['MA30'] = daily_mkt['avg_price'].rolling(30).mean()
        daily_mkt['MA90'] = daily_mkt['avg_price'].rolling(90).mean()

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.75, 0.25])

        # Price and Moving averages
        fig.add_trace(go.Scatter(x=daily_mkt['trade_date'], y=daily_mkt['avg_price'], name='Daily Avg Price', line=dict(color=NEUTRAL, width=1.2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=daily_mkt['trade_date'], y=daily_mkt['MA30'], name='30-Day Moving Average', line=dict(color=GOLD, width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=daily_mkt['trade_date'], y=daily_mkt['MA90'], name='90-Day Moving Average', line=dict(color=TEAL, width=2.5)), row=1, col=1)

        # Volume bars (bright emerald at 60% opacity)
        fig.add_trace(go.Bar(x=daily_mkt['trade_date'], y=daily_mkt['total_vol'], name='Volume (tons)', marker=dict(color=CARAMEL, opacity=0.6)), row=2, col=1)

        # Annotation for July 2024 Macroeconomic Event
        fig.add_vline(x=pd.to_datetime('2024-07-29'), line_width=1.5, line_dash="dash", line_color=DOWN_COLOR,
                      annotation_text="July 2024 FX Liberalization", annotation_position="top left", row=1, col=1)
        fig.add_vline(x=pd.to_datetime('2024-07-29'), line_width=1.5, line_dash="dash", line_color=DOWN_COLOR, row=2, col=1)

        apply_dark_plotly_layout(fig)
        fig.update_layout(
            height=540,
            margin=dict(l=20, r=20, t=70, b=20),
            hovermode='x unified',
            legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0),
        )
        fig.update_yaxes(title_text="Price (ETB/Feresula)", row=1, col=1)
        fig.update_yaxes(title_text="Volume (tons)", row=2, col=1)
        fig.update_xaxes(title_text="Trade Date", row=2, col=1)
        st.plotly_chart(fig, width="stretch")

        # Secondary Visuals
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Traded Volume by Processing Method")
            proc_vol = df.groupby('processing_type')['volume_ton'].sum().reset_index()
            fig_proc = px.pie(
                proc_vol,
                values='volume_ton',
                names='processing_type',
                color='processing_type',
                color_discrete_map={'Unwashed': GOLD, 'Washed': TEAL},
                labels={'processing_type': 'Processing Method', 'volume_ton': 'Volume (tons)'},
                hole=0.45,
            )
            fig_proc.update_traces(
                textposition='outside',
                textinfo='percent+label',
                textfont=dict(color=CREAM),
                outsidetextfont=dict(color=CREAM),
            )
            apply_dark_plotly_layout(fig_proc)
            fig_proc.update_layout(margin=dict(l=20, r=20, t=35, b=35), height=320, showlegend=False)
            st.plotly_chart(fig_proc, width="stretch")

        with c2:
            st.markdown("#### Quality Grade Price Distributions (ETB/Feresula)")
            grade_order = ['1', '2', '3', '4', '5']
            df_grade_filt = df[df['grade'].isin(grade_order)]
            fig_gr = px.box(
                df_grade_filt,
                x='grade',
                y='closing_price_birr',
                category_orders={'grade': grade_order},
                color='grade',
                labels={'grade': 'Grade', 'closing_price_birr': 'Price (ETB/Feresula)'},
                color_discrete_sequence=COFFEE_SCALE,
            )
            apply_dark_plotly_layout(fig_gr)
            fig_gr.update_layout(margin=dict(l=10, r=10, t=20, b=20), height=320, showlegend=False)
            st.plotly_chart(fig_gr, width="stretch")


    # =============================================================
    # MODULE 2: ORIGIN & QUALITY DEEP DIVE
    # =============================================================
    elif active_tab == "🗺️ Origin & Quality Deep Dive":
        col_sel1, col_sel2 = st.columns(2)
        with col_sel1:
            top_origins = df['origin'].value_counts().head(12).index.tolist()
            selected_origin = st.selectbox("Select Coffee Origin Region:", top_origins)
        with col_sel2:
            available_grades = sorted(df[df['origin'] == selected_origin]['grade'].unique().tolist())
            selected_grade = st.selectbox("Select Grade:", ['All Grades'] + available_grades)

        # Filter data
        origin_df = df[df['origin'] == selected_origin].copy()
        if selected_grade != 'All Grades':
            origin_df = origin_df[origin_df['grade'] == selected_grade]

        # Metrics for selected origin
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Transactions", f"{len(origin_df):,}")
        with m2:
            st.metric("Mean Price (ETB/Fer)", f"{origin_df['closing_price_birr'].mean():,.0f} ETB")
        with m3:
            st.metric("Volume Traded", format_compact_tons(origin_df['volume_ton'].sum()))
        with m4:
            n_hubs = origin_df['warehouse'].nunique()
            st.metric("Warehouse Hubs", f"{n_hubs} Hub{'s' if n_hubs != 1 else ''}")

        st.markdown(f"### Historical Price Behavior: {selected_origin} Coffee ({selected_grade})")

        grade_order = sorted(origin_df['grade'].astype(str).unique(), key=lambda g: (not g.isdigit(), g))
        fig_origin = px.scatter(
            origin_df.assign(grade=origin_df['grade'].astype(str)),
            x='trade_date', y='closing_price_birr',
            color='grade', size='volume_ton', size_max=14, opacity=0.75,
            category_orders={'grade': grade_order},
            hover_data={'symbol': True, 'warehouse': True, 'description': True, 'volume_ton': ':.1f'},
            color_discrete_sequence=SERIES,
            labels={
                'closing_price_birr': 'Price (ETB/Feresula)',
                'trade_date': 'Trade Date',
                'grade': 'Grade',
                'volume_ton': 'Volume (tons)',
                'symbol': 'Contract',
                'warehouse': 'Warehouse',
                'description': 'Description',
            },
        )
        fig_origin.update_traces(marker=dict(line=dict(width=0)))
        apply_dark_plotly_layout(fig_origin)
        fig_origin.update_layout(
            height=460, margin=dict(l=8, r=24, t=36, b=40), hovermode='closest',
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='left', x=0,
                        title=dict(text='Grade', side='left')),
        )
        if len(origin_df):
            pad = pd.Timedelta(days=30)
            fig_origin.update_xaxes(range=[origin_df['trade_date'].min() - pad, origin_df['trade_date'].max() + pad])
        fig_origin.update_xaxes(showspikes=False)
        st.plotly_chart(fig_origin, width="stretch")
        st.caption("Every dot is one ECX transaction; dot size shows the traded volume.")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Primary Warehouses Handling this Coffee")
            wh_counts = origin_df.groupby('warehouse')['volume_ton'].sum().reset_index().sort_values(by='volume_ton', ascending=False)
            if len(wh_counts) == 1:
                only_wh = wh_counts.iloc[0]
                st.metric(
                    label="Sole Warehouse Hub",
                    value=str(only_wh['warehouse']),
                    delta=f"{format_compact_tons(only_wh['volume_ton'])} (100% share)",
                    delta_color="off",
                    border=True,
                    help=f"Exact volume: {only_wh['volume_ton']:,.1f} tons",
                )
            else:
                fig_wh = px.bar(
                    wh_counts,
                    x='volume_ton',
                    y='warehouse',
                    orientation='h',
                    color='volume_ton',
                    labels={'volume_ton': 'Volume (tons)', 'warehouse': 'Warehouse'},
                    color_continuous_scale=COFFEE_SCALE,
                )
                apply_dark_plotly_layout(fig_wh)
                fig_wh.update_layout(
                    height=320,
                    margin=dict(l=10, r=10, t=10, b=10),
                    yaxis=dict(autorange="reversed"),
                    coloraxis_colorbar_title="Volume (tons)",
                )
                st.plotly_chart(fig_wh, width="stretch")
        with c2:
            st.markdown("#### Harvest Production Year Breakdown")
            prod_counts = origin_df.groupby('production_year')['volume_ton'].sum().reset_index()
            fig_py = px.bar(
                prod_counts,
                x='production_year',
                y='volume_ton',
                labels={'production_year': 'Harvest year', 'volume_ton': 'Volume (tons)'},
            )
            fig_py.update_traces(marker_color=GOLD)
            apply_dark_plotly_layout(fig_py)
            fig_py.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
            fig_py.update_xaxes(dtick=1)
            st.plotly_chart(fig_py, width="stretch")


    # =============================================================
    # MODULE 3: ML PRICE PREDICTION ENGINE (T+1 ONLY)
    # =============================================================
    elif active_tab == "🔮 ML Price Prediction Engine":
        feat_df = load_feature_data()
        if feat_df is None:
            st.error("Feature dataset not found. Please run feature engineering first.")
            st.stop()

        top_symbols = df['symbol'].value_counts().head(20).index.tolist()

        col_sym, col_mod = st.columns(2)
        with col_sym:
            sym = st.selectbox("Select Coffee Contract Symbol:", top_symbols, index=0)
        with col_mod:
            selected_model_name = st.selectbox("Predictive Model Architecture:", [
                "Ridge Regression (Linear Extrapolator)",
                "Random Forest Regressor (Ratio Target)",
                "XGBoost Regressor (Ratio Target)",
                "Fixed-weight blend (50/25/25)"
            ])

        # Filter data for this contract
        sym_data = feat_df[feat_df['symbol'] == sym].sort_values('trade_date').reset_index(drop=True)
        if sym_data.empty:
            st.warning("No historical observations for the requested symbol.")
            st.stop()
        latest_rec = sym_data.iloc[-1]
        raw_price = pd.to_numeric(latest_rec.get('closing_price_birr'), errors='coerce')
        curr_price = float(raw_price) if pd.notna(raw_price) and np.isfinite(raw_price) and raw_price > 0 else None
        curr_date = latest_rec['trade_date']

        st.markdown("---")

        model_key={'Ridge Regression (Linear Extrapolator)':'ridge',
            'Random Forest Regressor (Ratio Target)':'random_forest',
            'XGBoost Regressor (Ratio Target)':'xgboost',
            'Fixed-weight blend (50/25/25)':FIXED_BLEND_ID}[selected_model_name]
        prediction=forecast_observation(sym_data.iloc[[-1]],model_key,models.get(model_key))
        if prediction['status']!='available':
            st.info(prediction['reason'])
            st.caption(f"Selected model: {selected_model_name}. No forecast, confidence score or prediction interval is produced.")
        else:
            st.metric('Model forecast (ETB/Fer)',f"{prediction['pred_price']:,.2f}")
            st.caption(prediction['target_semantics'])
        if curr_price is not None:
            st.metric("Latest Stored Close (ETB/Fer)", f"{curr_price:,.0f} ETB")
        else:
            st.warning("Current price unavailable; no substitute price is shown.")

        recent_history = sym_data.tail(60)
        fig_pred = go.Figure()
        fig_pred.add_trace(go.Scatter(
            x=recent_history['trade_date'], y=recent_history['closing_price_birr'],
            mode='lines+markers', name='Stored historical closing prices',
            line=dict(color=GOLD, width=2), marker=dict(size=5, color=GOLD2),
        ))
        apply_dark_plotly_layout(fig_pred)
        fig_pred.update_layout(title=f"Stored price history for {sym}",
            xaxis_title="Observation date", yaxis_title="Price (ETB/Feresula)", height=500)
        st.plotly_chart(fig_pred, width="stretch")

        st.markdown("#### Legacy Research Benchmark Table")
        st.caption("Historical reported results; these do not establish current model availability or compatibility.")
        model_cmp_path = os.path.join(TAB_DIR, 'table_05_model_comparison.csv')
        if os.path.exists(model_cmp_path):
            st.dataframe(pd.read_csv(model_cmp_path), hide_index=True, width="stretch")


    # =============================================================
    # MODULE 4: SIMULATED TRADING COCKPIT (MARKET REPLAY MODE)
    # =============================================================
    elif active_tab == "💼 Simulated Trading Cockpit":
        import math
        from src.simulation.trading_engine import (
            ECXTradingSimulator,
            compute_equity_metrics,
            compute_ridge_signal_up_to_t,
            slice_replay_data_no_lookahead,
            step_replay_bar,
        )

        from src.simulation.performance import capture_nav, report_from_values, display_metrics

        st.caption(
            "Prices are the verified historical observations for the chosen contract, read after each trading day closes. "
            "An order fills at the next recorded price, which stands in for a real ECX closing price, "
            "and every buy and sell pays a 0.2% fee."
        )
        if model_availability['status']!='available':
            st.info(model_availability['reason'])

        # Setup bar: contract, window, and starting capital
        try:replay_contracts = backtest_instrument_options()
        except BacktestDataError as exc:st.error(str(exc));st.stop()
        window_options = {
            "From January 2025 (test period)": "2025-01-01",
            "Full 2021–2026 (includes model training years)": "",
        }

        cfg_col1, cfg_col2, cfg_col3 = st.columns([1.2, 1.8, 1.0])
        with cfg_col1:
            replay_sym = st.selectbox("Symbol / Warehouse / Production Year:", replay_contracts,
                format_func=lambda value:' / '.join(str(v) for v in json.loads(value)),
                index=default_instrument_index(replay_contracts), key="replay_cfg_sym")
        with cfg_col2:
            replay_win_label = st.selectbox(
                "Replay Window:", list(window_options.keys()), index=0, key="replay_cfg_win"
            )
            replay_start_date = window_options[replay_win_label]
        with cfg_col3:
            replay_init_cap = st.number_input(
                "Starting Capital (ETB):",
                min_value=100_000.0,
                max_value=10_000_000.0,
                value=1_000_000.0,
                step=100_000.0,
                key="replay_cfg_cap",
            )

        window_df = get_cached_replay_window(replay_sym, replay_start_date)
        if len(window_df) < 2:
            st.error(f"Insufficient rows for {replay_sym} in the selected window.")
            st.stop()

        config_sig = (replay_sym, replay_start_date, float(replay_init_cap))
        p0 = None if pd.isna(window_df.iloc[0]['closing_price_birr']) else number(window_df.iloc[0]['closing_price_birr'], 'price', positive=True)
        d0 = window_df.iloc[0]['trade_date']

        def _reset_replay_state():
            replacement = ECXTradingSimulator(initial_cash=replay_init_cap, allowed_symbols={replay_sym})
            timestamp(d0)
            st.session_state.replay_config_sig = config_sig
            st.session_state.replay_t = 0
            st.session_state.replay_playing = False
            st.session_state.replay_sim = replacement
            st.session_state.replay_pending_orders = []
            st.session_state.replay_active_brackets = {}
            st.session_state.replay_equity_history = [
                dict(capture_nav(replacement,d0,phase='initial'),bar_idx=0,price=p0)
            ]
            st.session_state.replay_fill_markers = []
            st.session_state.replay_last_events = []
            st.session_state._replay_skip_auto_tick = True

        if st.session_state.get("replay_config_sig") != config_sig or "replay_sim" not in st.session_state:
            _reset_replay_state()

        bt_ref = get_cached_backtest(replay_sym, float(replay_init_cap), replay_start_date)
        max_t = len(window_df) - 1
        supports_fragment_timer = hasattr(st, "fragment")

        def _advance_steps(n_steps: int):
            st.session_state._replay_skip_auto_tick = True
            sim_obj = st.session_state.replay_sim
            events_all = []
            for _ in range(n_steps):
                cur_t = st.session_state.replay_t
                if cur_t >= max_t:
                    st.session_state.replay_playing = False
                    break
                step_res = step_replay_bar(
                    window_df=window_df,
                    sim=sim_obj,
                    pending_orders=st.session_state.replay_pending_orders,
                    active_brackets=st.session_state.replay_active_brackets,
                    equity_history=st.session_state.replay_equity_history,
                    fill_markers=st.session_state.replay_fill_markers,
                    current_t=cur_t,
                    symbol=replay_sym,
                )
                st.session_state.replay_t = step_res['next_t']
                st.session_state.replay_pending_orders = step_res['pending_orders']
                events_all.extend(step_res['events'])
                if st.session_state.replay_t >= max_t:
                    st.session_state.replay_playing = False
                    break
            if events_all:
                st.session_state.replay_last_events = events_all

        def _render_replay_cockpit():
            # Auto-advance only on timer ticks while playing
            if st.session_state.get("replay_playing", False):
                if st.session_state.pop("_replay_skip_auto_tick", False):
                    pass
                elif st.session_state.replay_t < max_t:
                    sim_obj = st.session_state.replay_sim
                    step_res = step_replay_bar(
                        window_df=window_df,
                        sim=sim_obj,
                        pending_orders=st.session_state.replay_pending_orders,
                        active_brackets=st.session_state.replay_active_brackets,
                        equity_history=st.session_state.replay_equity_history,
                        fill_markers=st.session_state.replay_fill_markers,
                        current_t=st.session_state.replay_t,
                        symbol=replay_sym,
                    )
                    st.session_state.replay_t = step_res['next_t']
                    st.session_state.replay_pending_orders = step_res['pending_orders']
                    if step_res['events']:
                        st.session_state.replay_last_events = step_res['events']
                    if st.session_state.replay_t >= max_t:
                        st.session_state.replay_playing = False
                        st.rerun()
                else:
                    st.session_state.replay_playing = False
                    st.rerun()

            t = int(st.session_state.replay_t)
            sim: ECXTradingSimulator = st.session_state.replay_sim

            # Strict NO LOOK-AHEAD slice & assertion
            visible_df = slice_replay_data_no_lookahead(window_df, t)
            assert len(visible_df) == t + 1
            assert int(visible_df.index.max()) <= t

            curr_row = visible_df.iloc[-1]
            curr_price = None if pd.isna(curr_row['closing_price_birr']) else float(curr_row['closing_price_birr'])
            curr_date_str = pd.to_datetime(curr_row['trade_date']).strftime('%Y-%m-%d')

            # Replay playback controls
            ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([1.0, 1.0, 1.2, 1.0, 3.2])
            with ctrl1:
                st.button(
                    "Step (+1)",
                    key="replay_btn_step1",
                    disabled=(t >= max_t),
                    on_click=_advance_steps,
                    args=(1,),
                    width="stretch",
                )
            with ctrl2:
                st.button(
                    "+5",
                    key="replay_btn_step5",
                    disabled=(t >= max_t),
                    on_click=_advance_steps,
                    args=(5,),
                    width="stretch",
                )
            with ctrl3:
                if supports_fragment_timer:
                    play_label = "⏸ Pause" if st.session_state.replay_playing else "▶ Play"
                    if st.button(play_label, key="replay_btn_play", type="primary", disabled=(t >= max_t), width="stretch"):
                        st.session_state.replay_playing = not st.session_state.replay_playing
                        st.session_state._replay_skip_auto_tick = True
                        st.rerun()
                else:
                    st.button("Play (Step-only)", key="replay_btn_play_fallback", disabled=True, width="stretch")
            with ctrl4:
                st.button("↺ Reset", key="replay_btn_reset", on_click=_reset_replay_state, width="stretch")
            with ctrl5:
                price_text='unknown' if curr_price is None else f'{curr_price:,.0f} ETB/Fer'
                st.progress(t / max_t if max_t > 0 else 1.0, text=f"Step {t + 1} / {len(window_df)}  |  Date: {curr_date_str}  |  Reported price: {price_text}")

            if curr_price is None:
                st.warning('Unknown observation price: no execution price or valuation is fabricated. Advance to view later observations; unsuccessful immediate orders are not carried forward.')
                st.dataframe(visible_df[['trade_date','closing_price_birr']],hide_index=True)
                return

            # Show last fill / trigger feedback
            for ev in st.session_state.get("replay_last_events", [])[-3:]:
                if ev['status'] == 'EXECUTED':
                    d = ev['details']
                    st.toast(f"{ev['tag']} {d['action']} {d['volume_ton']:.2f}t @ {d['price_feresula']:,.0f} ETB (Fee {d['fee']:,.0f} ETB)")
                else:
                    st.warning(f"Pending {ev['tag']} order rejected: {ev['reason']}")

            # Portfolio & Ridge signal (computed strictly from rows 0..t)
            pos_dict = sim.positions.get(replay_sym, {'volume_ton': 0.0, 'avg_price_per_feresula': 0.0})
            held_tons = float(pos_dict['volume_ton'])
            inv_val = held_tons * sim.TON_TO_FERESULA * curr_price
            total_nav = sim.get_portfolio_valuation({replay_sym: curr_price})
            account = sim.accounting_summary({replay_sym: curr_price})
            player_report = report_from_values(st.session_state.replay_equity_history,sim.initial_cash,sim)
            current_nav = capture_nav(sim,curr_row['trade_date'],{replay_sym:curr_price})
            total_nav = current_nav['equity']
            inv_val = current_nav['holdings_value']
            pnl_etb = player_report['metrics']['net_profit']
            pnl_pct = player_report['metrics']['total_return'] * 100.0

            ridge_sig = compute_ridge_signal_up_to_t(
                window_df, t
            )

            # 4 Compact KPIs + Ridge signal bar
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                st.metric("Cash Balance", format_compact_etb(sim.cash), help=f"Cash display: {sim.cash:,.2f} ETB; the ledger retains full precision.")
            with k2:
                st.metric("Inventory Value", format_compact_etb(inv_val), help=f"Held: {held_tons:.3f} t ({inv_val:,.0f} ETB)")
            with k3:
                st.metric("Net Worth (NAV)", format_compact_etb(total_nav), help=f"NAV display: {total_nav:,.2f} ETB; historical fees are already reflected in cash.")
            with k4:
                st.metric("Net Profit (ETB)", format_compact_etb(pnl_etb, signed=True), delta=f"{pnl_pct:+.2f}%")

            if ridge_sig['status'] != 'available':
                st.info(ridge_sig['reason'])
            else:
                st.markdown(f"**Ridge next-observation signal:** {ridge_sig['signal']} | "
                            f"Forecast: {ridge_sig['pred_price']:,.0f} ETB ({ridge_sig['pred_return']*100:+.2f}%)")

            # Main workspace: Price Chart (left) + Order Ticket (right)
            chart_col, ticket_col = st.columns([2.2, 1.0])

            with chart_col:
                fig_price = go.Figure()
                x_idx = visible_df.index.tolist()
                date_strs = pd.to_datetime(visible_df['trade_date']).dt.strftime('%Y-%m-%d').tolist()

                fig_price.add_trace(go.Scatter(
                    x=x_idx,
                    y=visible_df['closing_price_birr'],
                    mode='lines+markers' if len(x_idx) < 40 else 'lines',
                    name=f'{replay_sym} Price',
                    line=dict(color=GOLD, width=2),
                    customdata=date_strs,
                    hovertemplate='Step %{x} (%{customdata})<br>Price: %{y:,.0f} ETB/Fer<extra></extra>',
                ))

                # BUY / SELL markers up to t
                buys = [m for m in st.session_state.replay_fill_markers if m['bar_idx'] <= t and m['action'] == 'BUY']
                sells = [m for m in st.session_state.replay_fill_markers if m['bar_idx'] <= t and m['action'] == 'SELL']
                if buys:
                    fig_price.add_trace(go.Scatter(
                        x=[b['bar_idx'] for b in buys],
                        y=[b['price'] for b in buys],
                        mode='markers',
                        name='BUY Fill',
                        marker=dict(symbol='triangle-up', size=13, color=UP_COLOR, line=dict(color='#1A120B', width=1)),
                        text=[f"{b['tag']} BUY {b['volume_ton']:.2f}t" for b in buys],
                        hovertemplate='%{text}<br>@ %{y:,.0f} ETB<extra></extra>',
                    ))
                if sells:
                    fig_price.add_trace(go.Scatter(
                        x=[s['bar_idx'] for s in sells],
                        y=[s['price'] for s in sells],
                        mode='markers',
                        name='SELL Fill',
                        marker=dict(symbol='triangle-down', size=13, color=DOWN_COLOR, line=dict(color='#1A120B', width=1)),
                        text=[f"{s['tag']} SELL {s['volume_ton']:.2f}t" for s in sells],
                        hovertemplate='%{text}<br>@ %{y:,.0f} ETB<extra></extra>',
                    ))

                # Resting pending limit lines & active SL/TP lines
                for po in st.session_state.replay_pending_orders:
                    if po['order_type'] == 'LIMIT' and po.get('limit_price'):
                        lcol = UP_COLOR if po['side'] == 'BUY' else DOWN_COLOR
                        fig_price.add_hline(
                            y=po['limit_price'], line_dash="dot", line_color=lcol,
                            annotation_text=f"Limit {po['side']} @ {po['limit_price']:,.0f}",
                        )
                brk = st.session_state.replay_active_brackets.get(replay_sym)
                if brk and held_tons > 0:
                    if brk.get('stop_loss'):
                        fig_price.add_hline(y=brk['stop_loss'], line_dash="dash", line_color=DOWN_COLOR, annotation_text=f"SL {brk['stop_loss']:,.0f}")
                    if brk.get('take_profit'):
                        fig_price.add_hline(y=brk['take_profit'], line_dash="dash", line_color=UP_COLOR, annotation_text=f"TP {brk['take_profit']:,.0f}")

                # Clean date tick labels on x-axis
                if len(x_idx) > 1:
                    tick_count = min(8, len(x_idx))
                    tick_positions = sorted(set(np.linspace(0, len(x_idx) - 1, tick_count, dtype=int).tolist()))
                    fig_price.update_xaxes(
                        tickmode='array',
                        tickvals=tick_positions,
                        ticktext=[date_strs[idx] for idx in tick_positions],
                    )

                apply_dark_plotly_layout(fig_price)
                fig_price.update_layout(
                    title=f"{' / '.join(str(v) for v in json.loads(replay_sym))} · price replay (prices shown up to step {t + 1} only)",
                    xaxis_title="Trade Date",
                    yaxis_title="Price (ETB/Feresula)",
                    height=460,
                    margin=dict(l=20, r=20, t=70, b=20),
                    legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0),
                )
                st.plotly_chart(fig_price, width="stretch")

            with ticket_col:
                with st.container(border=True):
                    st.markdown("#### Order Ticket")
                    side = st.segmented_control("Side", ["BUY", "SELL"], default="BUY", key="replay_order_side")
                    if side is None:
                        side = "BUY"
                    order_type = st.segmented_control("Type", ["MARKET", "LIMIT"], default="MARKET", key="replay_order_type")
                    if order_type is None:
                        order_type = "MARKET"

                    limit_price = None
                    if order_type == "LIMIT":
                        limit_price = st.number_input(
                            "Limit Price (ETB/Fer):",
                            min_value=100.0,
                            value=float(round(curr_price * (0.98 if side == "BUY" else 1.02), 2)),
                            step=50.0,
                            key="replay_limit_price",
                        )

                    ref_price = float(limit_price) if (order_type == "LIMIT" and limit_price) else curr_price

                    def _set_max_affordable():
                        st.session_state._replay_skip_auto_tick = True
                        cur_side = st.session_state.get("replay_order_side", "BUY") or "BUY"
                        if cur_side == "BUY":
                            cur_otype = st.session_state.get("replay_order_type", "MARKET") or "MARKET"
                            r_p = (
                                float(st.session_state.get("replay_limit_price", curr_price))
                                if cur_otype == "LIMIT"
                                else curr_price
                            )
                            aff_cost = sim.cash / (1.0 + sim.transaction_fee_pct)
                            max_ton = (aff_cost / (r_p + 1e-9)) / sim.TON_TO_FERESULA
                            max_ton = math.floor(max_ton * 1000.0) / 1000.0
                            if max_ton < 0.1:
                                st.warning("Available cash cannot fund the minimum 0.1-ton order.")
                                return
                        else:
                            max_ton = held_tons
                            if max_ton <= 0:
                                st.warning("No holdings are available to sell.")
                                return
                        st.session_state.replay_order_vol = max_ton

                    st.session_state.setdefault("replay_order_vol", 1.0)
                    v_col, max_col = st.columns([1.6, 1.0], vertical_alignment="bottom")
                    with v_col:
                        order_vol = st.number_input(
                            "Volume (Tons):",
                            min_value=held_tons if side == "SELL" and 0 < held_tons < 0.1 else 0.1,
                            max_value=500.0,
                            step=0.5,
                            key="replay_order_vol",
                        )
                    with max_col:
                        st.button("Max affordable", key="replay_btn_max", on_click=_set_max_affordable, width="stretch")

                    sl_price = None
                    tp_price = None
                    if side == "BUY":
                        use_brackets = st.checkbox("Attach Stop-Loss / Take-Profit", value=False, key="replay_use_brackets")
                        if use_brackets:
                            b1, b2 = st.columns(2)
                            with b1:
                                sl_price = st.number_input("Stop-Loss (ETB)", min_value=0.0, value=float(round(ref_price * 0.92, 0)), step=50.0, key="replay_sl_input")
                            with b2:
                                tp_price = st.number_input("Take-Profit (ETB)", min_value=0.0, value=float(round(ref_price * 1.12, 0)), step=50.0, key="replay_tp_input")

                    est_gross = float(order_vol) * sim.TON_TO_FERESULA * ref_price
                    est_fee = est_gross * sim.transaction_fee_pct
                    est_total = est_gross + est_fee if side == "BUY" else est_gross - est_fee

                    st.caption(f"Ref price ({'Limit' if order_type == 'LIMIT' else 'current t'}): **{ref_price:,.0f} ETB/Fer** (fills at t+1)")
                    st.caption(f"Est. Gross: **{est_gross:,.0f} ETB** | Fee (0.2%): **{est_fee:,.0f} ETB**")
                    st.caption(f"Est. {'Total Cost' if side == 'BUY' else 'Net Proceeds'}: **{est_total:,.0f} ETB**")

                    can_submit = t < max_t
                    preview = sim.preview_order(side, window_df.iloc[t]['trade_date'], replay_sym, order_vol, ref_price)
                    if preview['status'] == 'REJECTED':
                        st.warning(preview['reason'])

                    if st.button(
                        f"Confirm {side} ({order_type})",
                        key="replay_btn_confirm",
                        type="primary",
                        disabled=(not can_submit or preview['status'] != 'VALIDATED'),
                        width="stretch",
                    ):
                        st.session_state._replay_skip_auto_tick = True
                        st.session_state.replay_pending_orders.append({
                            'id': len(st.session_state.replay_pending_orders) + len(sim.trade_history) + 1,
                            'submitted_t': t,
                            'symbol': replay_sym,
                            'side': side,
                            'order_type': order_type,
                            'volume_ton': float(order_vol),
                            'limit_price': float(limit_price) if limit_price else None,
                            'stop_loss': float(sl_price) if (sl_price and sl_price > 0) else None,
                            'take_profit': float(tp_price) if (tp_price and tp_price > 0) else None,
                            'status': 'PENDING',
                        })
                        st.success(f"Queued {order_type} {side} {order_vol:.2f}t (will fill on step t+1{' if price triggers' if order_type=='LIMIT' else ''}).")

            # Lower Tabs: Positions | Open Orders | Trade Log | Performance
            tab_pos, tab_ord, tab_log, tab_perf = st.tabs(["Positions", "Open Orders", "Trade Log", "Performance"])

            with tab_pos:
                if held_tons > 0:
                    avg_entry = float(pos_dict['avg_price_per_feresula'])
                    basis = pos_dict['cost_basis_etb']
                    unreal_etb = account['positions'][replay_sym]['unrealized_pnl_etb']
                    unreal_pct = unreal_etb / basis * 100.0 if basis > 0 else 0.0
                    brk_now = st.session_state.replay_active_brackets.get(replay_sym, {})
                    pos_df = pd.DataFrame([{
                        'Symbol': replay_sym,
                        'Volume (t)': round(held_tons, 3),
                        'Avg Entry, before fees (ETB/Fer)': round(avg_entry, 2),
                        'Avg Acquisition Cost (ETB/Fer)': round(pos_dict['avg_cost_per_feresula'], 2),
                        'Remaining Cost Basis (ETB)': round(basis, 2),
                        'Current Price (ETB)': round(curr_price, 2),
                        'Market Value (ETB)': round(inv_val, 2),
                        'Unrealized P&L (ETB)': round(unreal_etb, 2),
                        'Return (%)': f"{unreal_pct:+.2f}%",
                        'Stop-Loss': brk_now.get('stop_loss') or "—",
                        'Take-Profit': brk_now.get('take_profit') or "—",
                    }])
                    st.dataframe(pos_df, hide_index=True, width="stretch")
                else:
                    st.info("No open coffee position. Submit a BUY order and advance 1 step to execute.")

            with tab_ord:
                pending_list = st.session_state.replay_pending_orders
                if pending_list:
                    st.dataframe(pd.DataFrame(pending_list), hide_index=True, width="stretch")
                    if st.button("Cancel All Open Orders", key="replay_btn_cancel_all"):
                        st.session_state._replay_skip_auto_tick = True
                        st.session_state.replay_pending_orders = []
                        st.rerun()
                else:
                    st.info("No pending open orders.")

            with tab_log:
                st.caption(f"Realized P&L after allocated entry/exit fees: {account['cumulative_realized_pnl']:,.2f} ETB | "
                           f"Unrealized P&L after entry fees: {account['unrealized_pnl']:,.2f} ETB | "
                           f"Cumulative fees (already included in P&L): {account['total_fees_paid']:,.2f} ETB")
                if sim.trade_history:
                    hist_df = pd.DataFrame([{k:v for k,v in row.items() if k != 'accounting'} for row in sim.trade_history])
                    st.dataframe(hist_df, hide_index=True, width="stretch")
                else:
                    st.info("No executed trades yet.")

            with tab_perf:
                eq_hist_df = pd.DataFrame(st.session_state.replay_equity_history)
                if player_report['unavailable']:
                    st.info('Unavailable metrics: ' + '; '.join(f"{key}: {reason}" for key,reason in player_report['unavailable'].items()))
                ghost_slice = bt_ref['equity_df'].iloc[:t+1].copy()
                assert len(ghost_slice) <= t+1, "Look-ahead violation in ghost equity slice!"
                ghost_x = list(range(len(ghost_slice)))
                ghost_ml_y = ghost_slice['ML_Signal_Strategy'].tolist() if bt_ref['ml_status']['status'] == 'available' else None
                ghost_bh_y = ghost_slice['Buy_and_Hold'].tolist() if 'Buy & Hold Benchmark' in bt_ref['stats'] else None

                fig_perf = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10, row_heights=[0.68, 0.32])
                fig_perf.add_trace(go.Scatter(x=eq_hist_df['bar_idx'], y=eq_hist_df['equity'], name='Player Portfolio', line=dict(color=GOLD, width=2.5)), row=1, col=1)
                if ghost_ml_y is not None:
                    fig_perf.add_trace(go.Scatter(x=ghost_x, y=ghost_ml_y, name='ML Signal Ghost (Ridge)', line=dict(color=TEAL, width=2, dash='dot')), row=1, col=1)
                if ghost_bh_y is not None:
                    fig_perf.add_trace(go.Scatter(x=ghost_x, y=ghost_bh_y, name='Buy & Hold Ghost', line=dict(color=NEUTRAL, width=1.8, dash='dash')), row=1, col=1)

                dd_series = [None if value is None else -100*value for value in player_report['drawdown']['values']]
                fig_perf.add_trace(
                    go.Scatter(
                        x=eq_hist_df['bar_idx'], y=dd_series, name='Player Drawdown (%)',
                        fill='tozeroy', fillcolor='rgba(224, 108, 90, 0.22)', line=dict(color=DOWN_COLOR, width=1.5),
                    ),
                    row=2, col=1,
                )
                apply_dark_plotly_layout(fig_perf)
                fig_perf.update_layout(
                    height=440,
                    margin=dict(l=20, r=20, t=65, b=20),
                    hovermode='x unified',
                    legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0),
                )
                fig_perf.update_yaxes(title_text="Portfolio Value (ETB)", row=1, col=1)
                fig_perf.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
                fig_perf.update_xaxes(title_text="Replay Step", row=2, col=1)
                st.plotly_chart(fig_perf, width="stretch")

                fees_so_far = account['total_fees_paid']
                st.caption(f"Cumulative Fees Paid: **{fees_so_far:,.2f} ETB** across **{len(sim.trade_history)}** executed orders.")

            # End-of-Replay Scorecard comparing Player vs ML Signal vs Buy & Hold
            if t >= max_t:
                st.markdown("---")
                st.markdown("### Replay Complete — Final Scorecard")
                player_stats = display_metrics(player_report)
                rows = [{'Participant': 'Player (You)', **player_stats}]
                if bt_ref['ml_status']['status'] == 'available':
                    rows.append({'Participant': 'ML Signal Strategy (Ridge)', **bt_ref['stats']['ML Signal Strategy (Ridge)']})
                else:
                    st.info(bt_ref['ml_status']['reason'])
                if 'Buy & Hold Benchmark' in bt_ref['stats']:
                    rows.append({'Participant': 'Buy & Hold Benchmark', **bt_ref['stats']['Buy & Hold Benchmark']})
                else:
                    st.info('Benchmark performance unavailable: the buy-and-hold benchmark is not run in this replay, so only your own results are scored.')
                scorecard_df = pd.DataFrame(rows)[['Participant', 'Net Profit (ETB)', 'Total Return (%)', 'Annualized Return (%)', 'Annualized Volatility (%)', 'Max Drawdown (%)', 'Sharpe Ratio', 'Trades Executed', 'Total Fees Paid (ETB)', 'Final Value (ETB)']]
                st.dataframe(scorecard_df.map(lambda value:'Unavailable' if pd.isna(value) else (f'{value:,.2f}' if isinstance(value,(int,float)) else value)), hide_index=True, width="stretch")
                st.caption(
                    "ACT/365.25; annual effective risk-free reference 7% (no cash interest credited). "
                    "Annualized volatility/Sharpe require complete uniform actual intervals and at least two returns; zero-volatility Sharpe is unavailable. "
                    "Drawdown is a positive loss percentage in tables and negative in the chart. Short-period annualized returns are extrapolations. "
                    "Fixed-50-ton benchmark exposure may differ; failed orders are not invested performance. Metrics are descriptive, not significance evidence."
                )

        if supports_fragment_timer:
            run_int = 0.8 if st.session_state.get("replay_playing", False) else None

            @st.fragment(run_every=run_int)
            def _replay_fragment():
                _render_replay_cockpit()

            _replay_fragment()
        else:
            _render_replay_cockpit()


    # =============================================================
    # MODULE 5: QUANTITATIVE STRATEGY BACKTESTING
    # =============================================================
    elif active_tab == "📈 Quantitative Strategy Backtesting":
        st.markdown(
            "Data from **January 2025 onward** (the test period), prepared separately for each exact contract "
            "(coffee type, warehouse and production year). Indicators only ever use earlier prices. "
            "This page checks the data; full strategy runs are not enabled in the dashboard."
        )

        col_bt1, col_bt2 = st.columns(2)
        with col_bt1:
            try:top_liquid = backtest_instrument_options()
            except BacktestDataError as exc:st.error(str(exc));st.stop()
            bt_symbol = st.selectbox("Select exact instrument for preparation:", top_liquid,
                format_func=lambda value:' / '.join(str(v) for v in json.loads(value)),
                index=default_instrument_index(top_liquid))
        with col_bt2:
            init_cap = st.number_input("Starting Virtual Capital (ETB):", min_value=100_000.0, max_value=10_000_000.0, value=1_000_000.0, step=100_000.0)

        with st.spinner("Preparing verified retrospective instrument observations..."):
            bt_results = get_cached_backtest(bt_symbol, float(init_cap), '2025-01-01')
            if bt_results['status']=='prepared':
                st.info(bt_results['reason']);st.info(model_availability['reason'])
                counts=bt_results['preparation']['counts']
                st.dataframe(pd.DataFrame([{'Strategy': k, 'Eligible decisions': v, 'Observations': counts['observations']} for k,v in counts['eligible'].items()]),hide_index=True)
                st.stop()
            if bt_results['status'] == 'unavailable':
                st.warning(bt_results['reason'])
                st.stop()
            if bt_results['ml_status']['status'] != 'available':
                st.info(bt_results['ml_status']['reason'])
            eq_df = bt_results['equity_df']
            stats = bt_results['stats']

        st.markdown("### Strategy Performance Leaderboard — Retrospective 2025-01-01+")
        stats_df = pd.DataFrame(stats).T.reset_index().rename(columns={'index': 'Strategy'})
        # Format numeric columns with thousands separators for readability
        for col in stats_df.columns:
            if col == 'Strategy':
                continue
            try:
                vals = pd.to_numeric(stats_df[col], errors='coerce')
                stats_df[col] = vals.apply(lambda value:'Unavailable' if pd.isna(value) or not np.isfinite(value) else f'{value:,.2f}')
            except Exception:
                pass
        st.dataframe(stats_df, hide_index=True, width="stretch")
        st.caption(
            "Note: Window is retrospective 2025-01-01+. `Total Fees Paid (ETB)` includes the entry buy fee of any still-open position at window end "
            "(and returns mark that open position to market value), so fee totals differ slightly from closed round-trip fee sums in the thesis. "
            "ACT/365.25; risk-free reference 7% annually. Annualized volatility/Sharpe are unavailable on irregular or incomplete histories; "
            "zero-volatility Sharpe is undefined. The fixed-50-ton primary benchmark can have unequal capital exposure. No statistical superiority is implied."
        )

        # Plot Equity Curves
        st.markdown("### Cumulative Portfolio Growth Over Time — Retrospective 2025-01-01+ (ETB)")
        fig_bt = go.Figure()
        fig_bt.add_trace(go.Scatter(x=eq_df['date'], y=eq_df['Buy_and_Hold'], name='Buy & Hold Benchmark', line=dict(color=NEUTRAL, width=2, dash='dash')))
        fig_bt.add_trace(go.Scatter(x=eq_df['date'], y=eq_df['SMA_Crossover'], name='SMA Trend Crossover (7/21)', line=dict(color=TEAL, width=2)))
        fig_bt.add_trace(go.Scatter(x=eq_df['date'], y=eq_df['RSI_Strategy'], name='RSI Mean Reversion', line=dict(color=GOLD, width=2)))
        if bt_results['ml_status']['status'] == 'available':
            fig_bt.add_trace(go.Scatter(x=eq_df['date'], y=eq_df['ML_Signal_Strategy'], name='ML Signal Strategy (Ridge)', line=dict(color=LILAC, width=2.5)))

        apply_dark_plotly_layout(fig_bt)
        fig_bt.update_layout(
            title=f"OOS Equity Curves — {bt_symbol}",
            xaxis_title="Trade Date", yaxis_title="Portfolio Value (ETB)",
            height=540, margin=dict(l=20, r=20, t=90, b=20),
            hovermode='x unified',
            legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0),
        )
        st.plotly_chart(fig_bt, width="stretch")


    # =============================================================
    # MODULE 6: ACADEMIC THESIS GUIDE & TEAM
    # =============================================================
    elif active_tab == "🎓 Academic Thesis Guide & Team":
        st.markdown("""
        This platform is our senior project for predicting ECX coffee prices and testing trading ideas on historical data.
        Below are the team, the report structure and the research figures.
        """)

        t1, t2, t3 = st.tabs(["👥 Team", "📑 Thesis Report Chapters", "📊 Research Visualizations"])

        with t1:
            st.markdown("""
            ### Team and responsibilities
            Senior project team, HiLCoE School of Computer Science and Technology · Advisor: **Dr. Eyob N.**

            | Team member | Area | What it covers |
            | :--- | :--- | :--- |
            | **Mearon Daniel** | **Data Collection, Preprocessing & Feature Engineering** | Raw ECX trade records, cleaning and unit conversion (feresula and tons), building daily price series for each contract, and the price features (lags, moving averages, RSI) that only use earlier data. |
            | **Zekarias Habtamu** | **Machine Learning, Model Evaluation & Price Prediction** | Training and comparing the forecasting models against the persistence baseline, walk-forward evaluation, error metrics (RMSE, MAE, MAPE) and the price prediction page. |
            | **Biniyam Ambachew** | **Trading Simulation, Backtesting & Portfolio Performance** | The paper-trading engine (orders, 0.2% fee, next-day fills), the SMA, RSI and buy-and-hold strategies, and portfolio results such as return, drawdown and Sharpe ratio. |
            | **Adonawit Fiseha** | **System Architecture, Dashboard, Testing & Deployment** | Overall system design, the Streamlit dashboard, automated and manual testing, and running and deploying the platform. |
            """)

        with t2:
            st.markdown("""
            ### Standard Thesis Chapters Breakdown
            - **Chapter 1: Introduction**
              - Background of Ethiopian coffee and the Ethiopia Commodity Exchange (ECX).
              - Problem Statement, Objectives (General & Specific), Scope, and Significance.
            - **Chapter 2: Literature Review**
              - Coffee pricing dynamics, commodity exchanges in developing economies.
              - Traditional econometrics (ARIMA/SARIMA) vs. Modern Machine Learning (Random Forests, Gradient Boosting, Deep Learning).
              - Simulation platforms and automated trading systems.
            - **Chapter 3: Methodology and Data Engineering**
              - Dataset description (14,571 records from 2021 to 2026).
              - Data cleaning, feature extraction (origin, grade, processing method).
              - Temporal feature engineering (lags, rolling volatility, market index).
              - Time-series cross-validation strategy.
            - **Chapter 4: Results, Model Evaluation & Trading Simulation**
              - Model performance comparison ($R^2$, RMSE, MAE, MAPE, Directional Accuracy).
              - Economic interpretation of the 2024 FX reform regime shift on model extrapolation.
              - Simulation results: Sharpe ratios, returns, and drawdowns.
            - **Chapter 5: System Implementation & User Interface**
              - Web platform architecture, interactive components, real-time forecasting.
            - **Chapter 6: Conclusion and Future Work**
              - Summary of findings, practical implications for ECX stakeholders, limitations, and future directions.
            """)

        with t3:
            st.markdown("### Generated Publication Figures")
            fig_files = [
                ("Figure 1: Price Trajectory (2021-2026)", "fig01_ecx_coffee_price_trend.png"),
                ("Figure 2: Price Comparison by Origin", "fig02_price_by_origin.png"),
                ("Figure 3: Washed vs. Unwashed Boxplot", "fig03_washed_vs_unwashed.png"),
                ("Figure 4: Quality Grade Hierarchy", "fig04_price_by_grade.png"),
                ("Figure 5: Warehouse Volume Distribution", "fig05_warehouse_volume.png"),
                ("Figure 6: Seasonality and Harvest Effect", "fig06_seasonality_analysis.png"),
                ("Figure 7: Out-of-Sample Model Predictions", "fig07_actual_vs_predicted.png"),
                ("Figure 8: XGBoost Feature Importance", "fig08_feature_importance.png")
            ]

            for title, fname in fig_files:
                fpath = os.path.join(FIG_DIR, fname)
                if os.path.exists(fpath):
                    st.markdown(f"**{title}**")
                    st.image(fpath, width="stretch")

    st.markdown('<div class="fineprint">Research and education tool using historical ECX data. Simulated trades only; '
                'nothing here is financial advice.</div>', unsafe_allow_html=True)


if __name__ == '__main__':
    main()
