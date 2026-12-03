# HiLCoE School of Computer Science and Technology
## Senior Project Deliverable 3: System Design Specification Document (SDD & ODD)

---

### Preliminary Pages

#### Title Page (Formatted according to HiLCoE Annex B)

```
================================================================================
MACHINE LEARNING-BASED COFFEE PRICE PREDICTION AND TRADING SIMULATION PLATFORM FOR ECX
SYSTEM DESIGN SPECIFICATION (SDD & ODD)

Prepared by:
[STUDENT 1 NAME] (ID: ____________)
[STUDENT 2 NAME] (ID: ____________)
[STUDENT 3 NAME] (ID: ____________)
[STUDENT 4 NAME] (ID: ____________)

A SENIOR PROJECT DOCUMENT SUBMITTED TO THE UNDERGRADUATE PROGRAMME OFFICE 
IN PARTIAL FULFILLMENT OF THE REQUIREMENTS FOR THE DEGREE OF 
BACHELOR OF SCIENCE IN COMPUTER SCIENCE / SOFTWARE ENGINEERING

Advisor:
[ADVISOR NAME]

SPRING 2026
ADDIS ABABA, ETHIOPIA
================================================================================
```

---

### Table of Contents
- **PART 1: SYSTEM DESIGN DOCUMENT (SDD)**
  1. Introduction / Overview
     - 1.1 Purpose of the System Design Document
     - 1.2 Relationship to Previous Deliverables (SRS)
     - 1.3 Design Goals and Non-Functional Objectives
  2. Software Architecture
     - 2.1 Architectural Pattern Evaluation & Selection
     - 2.2 Selected Layered (3-Tier) Architecture Overview
     - 2.3 Hardware / Software Deployment Mapping
     - 2.4 Data Persistence and Storage Architecture
     - 2.5 Security, Error Handling, and Validation Policies
  3. Subsystem Decomposition & Interaction
     - 3.1 Subsystem Decomposition Diagram
     - 3.2 Description of Subsystems
     - 3.3 Inter-Subsystem Communication & Data Flow
- **PART 2: OBJECT DESIGN DOCUMENT (ODD)**
  4. Introduction / Overview
     - 4.1 Purpose of the Object Design Document
     - 4.2 Engineering Trade-Offs (Buy vs. Build, Performance vs. Memory)
     - 4.3 Design Guidelines, Conventions, and Boundary Rules
  5. Package Architecture & Dependencies
     - 5.1 Package Decomposition Diagram
     - 5.2 Package Catalog & Responsibilities
  6. Class Interfaces & Specifications
     - 6.1 Package `src.data_preprocessing`
     - 6.2 Package `src.feature_engineering`
     - 6.3 Package `src.models`
     - 6.4 Package `src.simulation`
  7. References (IEEE Standards)
  8. Annexes

---

# PART 1: SYSTEM DESIGN DOCUMENT (SDD)

## 1. Introduction / Overview

### 1.1 Purpose of the System Design Document
The System Design Document (SDD) bridges the gap between the functional/non-functional requirements specified in the Software Requirements Specification (SRS) and the actual program implementation. It defines the high-level architecture of the **Machine Learning-Based Coffee Price Prediction and Trading Simulation Platform for ECX**, decomposing the platform into decoupled subsystems, specifying hardware/software mapping, data persistence strategies, and system-level communication flows according to Object-Oriented Software Engineering (OOSE) methodologies.

### 1.2 Relationship to Previous Deliverables (SRS)
The SRS (Deliverable 2) established the operational requirements and user-level use cases (e.g., UC-03 ML Forecasting, UC-05 Order Execution, UC-07 Strategy Backtesting). This SDD defines *how* those use cases are realized in software through modular subsystems, scalable design patterns, and hardware deployment topologies.

### 1.3 Design Goals and Non-Functional Objectives
The system architecture is governed by five primary design goals:
1. **Modularity & Decoupling**: Each subsystem (Data Ingestion, ML Inference, Simulation, Web UI) must operate with well-defined APIs to allow independent enhancement by individual team members without side effects.
2. **Computational Performance & Low Latency**: In-memory caching and vectorization to support real-time user query response ($< 500\text{ ms}$ for forecasts, $< 1.5\text{ s}$ for page renders).
3. **Statistical Robustness & Extrapolation Stability**: The ML subsystem must resist structural inflation breaks (e.g., the July 2024 FX liberalization) through stationary target formulations.
4. **State Integrity**: The paper trading engine must enforce double-entry cash and commodity inventory conservation across all simulated operations.
5. **Cross-Platform Portability**: Complete operating system independence across Windows, Linux, and macOS platforms.

---

## 2. Software Architecture

### 2.1 Architectural Pattern Evaluation & Selection
Three candidate architectural patterns were evaluated for the platform:

| Architecture | Evaluation for ECX Platform | Decision |
| :--- | :--- | :--- |
| **Microservices Architecture** | Excessive operational overhead, distributed network latency, unnecessary deployment complexity for an academic thesis platform. | Rejected |
| **Monolithic Script Architecture** | Tight coupling between UI, data scripts, and models; high risk of merge conflicts across the 4 students; poor maintainability. | Rejected |
| **Layered 3-Tier / MVC Architecture** | Clean separation between Data Layer, Domain Logic / Analytics Layer, and Presentation Layer; matches OOSE principles and student task divisions. | **Selected** |

### 2.2 Selected Layered (3-Tier) Architecture Overview

The system is organized into three clean layers:
1. **Presentation Layer (Tier 1)**: Developed using Streamlit and Plotly. Handles user interactions, dashboard routing, interactive parameter controls, reactive re-rendering, and KPI presentation.
2. **Business & Domain Logic Layer (Tier 2)**: Encapsulates all algorithmic and computational intelligence:
   - *Data Processing & Normalization Engine*
   - *Feature Engineering & Market Composite Engine*
   - *Machine Learning Benchmarking & Inference Suite*
   - *ECX Paper Trading Simulation & Matching Engine*
   - *Quantitative Strategy Backtesting Engine*
3. **Data & Persistence Layer (Tier 3)**: Manages local data persistence, including raw transaction Excel files, processed/cleaned CSV datasets, serialized `.joblib` machine learning models, and in-memory session states.

```
+-----------------------------------------------------------------------------------+
|                        TIER 1: PRESENTATION LAYER (UI)                            |
|                                                                                   |
|  [Market Overview]  [Origin Deep-Dive]  [ML Forecast]  [Trading Cockpit] [Backtest]
|                                  ▲                                                |
|                                  │ (HTTP / Python In-Process Calls)               |
|                                  ▼                                                |
+-----------------------------------------------------------------------------------+
|                   TIER 2: BUSINESS & DOMAIN LOGIC LAYER                           |
|                                                                                   |
|  +---------------------+   +---------------------+   +-------------------------+  |
|  | Data Cleaning &     |   | Feature Engineering |   | ML Forecasting Engine   |  |
|  | Symbol Decomposer   |──►| & VWAP Calculator   |──►| (Ridge, RF, XGB, Blend) |  |
|  +---------------------+   +---------------------+   +-------------------------+  |
|                                                                 │                 |
|                                                                 ▼                 |
|  +-----------------------------------------------+   +-------------------------+  |
|  | Quantitative Backtesting Engine               |◄──| ECX Trading Simulator  |  |
|  | (SMA Crossover, RSI, ML Signals, Sharpe)     |   | (Cash, Inventory, Fees) |  |
|  +-----------------------------------------------+   +-------------------------+  |
|                                  ▲                                                |
|                                  │ (File I/O / Object Serialization)              |
|                                  ▼                                                |
+-----------------------------------------------------------------------------------+
|                      TIER 3: DATA & PERSISTENCE LAYER                             |
|                                                                                   |
|   [Raw Excel Transactions]      [Processed Clean CSVs]     [Serialized Models]    |
|   (ecx_coffee_data_*.xlsx)      (ecx_coffee_*.csv)         (*.joblib Files)       |
+-----------------------------------------------------------------------------------+
```

### 2.3 Hardware / Software Deployment Mapping

The deployment model is mapped in the UML Deployment Diagram below:

```mermaid
deploymentDiagram
    node ClientDevice as "Client Browser Node" {
        artifact WebBrowser as "Chrome / Edge / Firefox"
        artifact DashboardUI as "Streamlit Reactive DOM"
    }

    node ServerHost as "Host Compute Node (Local / Cloud Server)" {
        node PythonRuntime as "Python 3.10+ Virtual Environment" {
            artifact StreamlitServer as "Streamlit Web Server (Port 8501)"
            artifact MLRuntime as "Scikit-Learn & XGBoost Engine"
            artifact SimEngine as "ECX Trading Simulation Runtime"
        }
        
        node FileStorage as "Local Persistent Storage" {
            file RawExcel as "data/raw/*.xlsx"
            file ProcessedCSV as "data/processed/*.csv"
            file SavedModels as "models/saved/*.joblib"
            file GeneratedReports as "reports/figures/*.png & tables/*.csv"
        }
    }

    WebBrowser -- StreamlitServer : "WebSocket / HTTP (localhost:8501)"
    StreamlitServer -- MLRuntime : "In-process Function Call"
    StreamlitServer -- SimEngine : "In-process Session Call"
    MLRuntime -- SavedModels : "joblib.load()"
    MLRuntime -- ProcessedCSV : "pandas.read_csv()"
```

### 2.4 Data Persistence and Storage Architecture
The platform opts for a file-based columnar storage model optimized for analytical time-series workloads:
1. **Raw Ingestion Archive**: `data/raw/ecx_coffee_data_2021_2026.xlsx` containing original historical transactions.
2. **Processed Clean Storage**: `data/processed/ecx_coffee_cleaned.csv` containing normalized domain fields, unit-converted feresulas/kg, and parsed origin/grade attributes.
3. **Engineered Feature Mart**: `data/processed/ecx_coffee_features.csv` storing lag indicators, rolling volatilities, RSI oscillators, and composite VWAP metrics.
4. **Model Weight Registry**: Serialized scikit-learn and XGBoost pipelines saved via `joblib` in `models/saved/` alongside metadata dictionaries recording training columns and timestamps.
5. **Session State Memory**: Active virtual trading positions, cash balances, and trade ledgers are persisted in Streamlit's `st.session_state` to enable continuous interaction without database overhead.

### 2.5 Security, Error Handling, and Validation Policies
- **Input Validation**: Boundary checks prevent negative order volumes, non-existent symbol executions, or trades exceeding available liquid cash.
- **Fail-Safe Fallbacks**: If an infrequent coffee symbol lacks sufficient historical trades for 20-day lags, the system falls back to regional market medians rather than throwing null pointer exceptions.
- **Data Immutability**: Raw files remain read-only; preprocessing scripts write strictly to designated `data/processed/` directories.

---

## 3. Subsystem Decomposition & Interaction

### 3.1 Subsystem Decomposition Diagram

```mermaid
flowchart TD
    subgraph S1["Subsystem 1: Data Engineering"]
        DP["Data Preprocessor"]
        Parser["Symbol Parser & Unit Converter"]
        EDA["EDA & Statistical Generator"]
    end

    subgraph S2["Subsystem 2: Quantitative Feature Engineering"]
        FE["Feature Generator"]
        VWAP["Market Composite VWAP Engine"]
        Lags["Lag & Technical Indicator Module"]
    end

    subgraph S3["Subsystem 3: Machine Learning Engine"]
        Trainer["Model Benchmarking Pipeline"]
        RidgeMod["Ridge Regressor"]
        RFMod["Random Forest Regressor"]
        XGBMod["XGBoost Regressor"]
        EnsembleMod["Hybrid Weighted Blend (50/25/25)"]
        Inference["Live Inference Engine"]
    end

    subgraph S4["Subsystem 4: Simulation & Backtesting"]
        Sim["ECX Trading Simulator"]
        OrderBook["Order Validation & Fee Handler"]
        Backtester["Quantitative Strategy Backtester"]
    end

    subgraph S5["Subsystem 5: UI & Presentation"]
        UI["Streamlit Interactive Web App"]
    end

    DP --> Parser
    Parser --> EDA
    Parser --> FE
    FE --> VWAP
    VWAP --> Lags
    Lags --> Trainer
    Trainer --> RidgeMod & RFMod & XGBMod & EnsembleMod
    EnsembleMod --> Inference
    Inference --> Backtester
    Inference --> UI
    Sim --> OrderBook
    OrderBook --> Backtester
    Backtester --> UI
    Sim --> UI
    EDA --> UI
```

### 3.2 Description of Subsystems
1. **Subsystem 1: Data Engineering**: Ingests raw multi-year Excel spreadsheets, cleans anomalies, parses contract symbols via regular expressions into structured fields, applies unit conversion formulas, and outputs clean CSV tables.
2. **Subsystem 2: Quantitative Feature Engineering**: Calculates symbol-specific temporal lags ($t-1$ to $t-20$), moving windows ($7, 14, 30$ days), technical momentum indicators (RSI-14), and market-wide composite VWAP indices.
3. **Subsystem 3: Machine Learning Engine**: Employs chronological train/test splits, fits four distinct model architectures on stationary return targets, computes academic validation metrics, and exposes single-vector inference APIs.
4. **Subsystem 4: Simulation & Backtesting Engine**: Replicates the physical execution rules of ECX, including unit conversion, $0.2\%$ transaction costs, and portfolio accounting. Evaluates automated quantitative trading rules against historical data.
5. **Subsystem 5: UI & Presentation**: Renders the multi-tab interactive Streamlit dashboard, manages cache state, and formats visual plots using Plotly.

---

# PART 2: OBJECT DESIGN DOCUMENT (ODD)

## 4. Introduction / Overview

### 4.1 Purpose of the Object Design Document
The Object Design Document (ODD) refines the subsystem specifications into concrete software classes, package hierarchies, method signatures, argument types, return structures, and exception-handling contracts, adhering to Object-Oriented Software Engineering (OOSE) principles.

### 4.2 Engineering Trade-Offs

#### Trade-Off 1: Direct Price Target vs. Relative Return Target Formulation
- **Option A (Direct Price Regression)**: Train models directly to predict $P_{t+1}$ in ETB.
  - *Drawback*: Tree-based algorithms (Random Forest, XGBoost) split on orthogonal feature thresholds and **cannot extrapolate** values outside their training distribution. When the July 2024 FX reform tripled market prices from $3,500\text{ ETB}$ to $>12,000\text{ ETB}$, tree models predicted a flat ceiling, yielding a negative $R^2$ ($-0.246$).
- **Option B (Stationary Relative Return Formulation - Selected)**: Train models to predict the price ratio:
  $$y_{\text{target}} = \frac{P_{t+1}}{P_t}$$
  At inference time, the forecasted price is computed dynamically:
  $$\hat{P}_{t+1} = P_t \times \hat{y}_{\text{target}}$$
  - *Benefit*: The ratio is stationary around $1.0$, allowing tree ensembles to generalize accurately regardless of macroeconomic currency devaluations.

#### Trade-Off 2: In-Memory Caching vs. Database Server
- **Selected**: Streamlit's `@st.cache_data` and `@st.cache_resource` decorators over a separate relational database.
- *Rationale*: Eliminates external database installation and configuration dependencies for academic examiners, while providing sub-millisecond memory access for the 14,571 records.

### 4.3 Design Guidelines, Conventions, and Boundary Rules
- **Naming Conventions**: Strict PEP 8 standards. Classes are PascalCase (`ECXTradingSimulator`, `FeatureExtractor`), functions and variables are snake_case (`closing_price_birr`, `calculate_metrics`).
- **Type Annotations**: Comprehensive Python type hints (`str`, `float`, `pd.DataFrame`, `dict`).
- **Constants**: Defined at class or module level in UPPERCASE (e.g., `KG_PER_FERESULA = 17.0`, `TRANSACTION_FEE_PCT = 0.002`).

---

## 5. Package Architecture & Dependencies

### 5.1 Package Decomposition Diagram

```mermaid
classDiagram
    namespace src_data_preprocessing {
        class DataPreprocessor
        class SymbolParser
    }

    namespace src_feature_engineering {
        class FeatureExtractor
        class MarketIndexCalculator
    }

    namespace src_models {
        class ModelTrainer
        class ModelEvaluator
        class HybridEnsemble
    }

    namespace src_simulation {
        class ECXTradingSimulator
        class QuantitativeBacktester
        class Position
        class TradeRecord
    }

    namespace app {
        class DashboardController
        class Visualizer
    }

    src_data_preprocessing --> src_feature_engineering : supplies cleaned data
    src_feature_engineering --> src_models : supplies feature matrix
    src_models --> src_simulation : provides forecasts
    src_feature_engineering --> src_simulation : provides price series
    src_simulation --> app : supplies portfolio & backtest data
    src_models --> app : supplies inference & metrics
    src_data_preprocessing --> app : supplies market overview
```

---

## 6. Class Interfaces & Specifications

### 6.1 Package `src.data_preprocessing`

#### Class: `SymbolParser`
Decomposes raw ECX commodity contract strings into domain attributes.

```python
class SymbolParser:
    """Parses ECX contract symbols and descriptions into origin, processing, and grade."""
    
    @staticmethod
    def clean_origin_name(origin_raw: str, is_byproduct: bool, warehouse: str) -> str:
        """
        Normalizes variations of Ethiopian regional origins.
        
        Parameters:
            origin_raw (str): Raw extracted origin substring.
            is_byproduct (bool): Flag indicating if contract is secondary by-product.
            warehouse (str): Warehouse location name used for fallback mapping.
            
        Returns:
            str: Canonical origin name (e.g., 'Sidama', 'Yirgachefe', 'Addis Ababa').
        """
        pass

    @staticmethod
    def parse_coffee_description(desc: str, warehouse: str) -> tuple[str, str, str, bool]:
        """
        Decomposes contract description.
        
        Parameters:
            desc (str): Full contract description (e.g., 'Local Washed Sidama 2').
            warehouse (str): Warehouse location.
            
        Returns:
            tuple: (processing_type: str, origin: str, grade: str, is_byproduct: bool)
        """
        pass
```

---

### 6.2 Package `src.feature_engineering`

#### Class: `FeatureExtractor`
Calculates lagged returns, rolling windows, volatility, and technical indicators.

```python
class FeatureExtractor:
    """Generates time-series and technical features for machine learning models."""
    
    @staticmethod
    def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
        """
        Computes the Relative Strength Index (RSI).
        
        Parameters:
            series (pd.Series): Historical closing price series.
            period (int): Lookback period in days (default: 14).
            
        Returns:
            pd.Series: RSI values bounded in [0, 100].
        """
        pass

    @staticmethod
    def create_market_index(df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the daily Volume-Weighted Average Price (VWAP) across all contracts.
        
        Parameters:
            df (pd.DataFrame): Cleaned transaction dataframe.
            
        Returns:
            pd.DataFrame: Daily table with market_vwap, market_total_vol, and rolling VWAP.
        """
        pass

    @classmethod
    def engineer_features(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        Orchestrates full feature extraction pipeline.
        
        Parameters:
            df (pd.DataFrame): Cleaned ECX dataframe.
            
        Returns:
            pd.DataFrame: Feature mart with lags (1..20), rolling stats, and relative target.
        """
        pass
```

---

### 6.3 Package `src.simulation`

#### Class: `ECXTradingSimulator`
Replicates account management, order execution, and fee structures on the ECX.

```python
class ECXTradingSimulator:
    """Simulates spot trading on the Ethiopia Commodity Exchange."""
    
    KG_PER_FERESULA: float = 17.0
    TON_TO_FERESULA: float = 1000.0 / 17.0  # ~58.8235 feresulas per ton
    TRANSACTION_FEE_PCT: float = 0.002     # 0.2% ECX fee

    def __init__(self, initial_cash: float = 1_000_000.0, transaction_fee_pct: float = 0.002) -> None:
        """
        Initializes paper trading account.
        
        Parameters:
            initial_cash (float): Starting liquid balance in ETB (default: 1,000,000).
            transaction_fee_pct (float): Exchange fee rate (default: 0.002).
        """
        self.initial_cash: float = initial_cash
        self.cash: float = initial_cash
        self.transaction_fee_pct: float = transaction_fee_pct
        self.positions: dict[str, dict[str, float]] = {}
        self.trade_history: list[dict] = []
        self.equity_curve: list[dict] = []

    def get_portfolio_valuation(self, current_prices: dict[str, float]) -> float:
        """
        Calculates total portfolio valuation (Liquid Cash + Market Value of Inventory).
        
        Parameters:
            current_prices (dict): Mapping of symbol to current closing price per feresula.
            
        Returns:
            float: Total marked-to-market portfolio value in ETB.
        """
        pass

    def buy(self, date: str, symbol: str, volume_ton: float, price_per_feresula: float) -> dict:
        """
        Executes a simulated BUY order.
        
        Parameters:
            date (str): Execution trade date.
            symbol (str): ECX contract symbol.
            volume_ton (float): Quantity ordered in metric tons.
            price_per_feresula (float): Unit price in ETB per feresula.
            
        Returns:
            dict: Execution status dictionary ('status': 'EXECUTED' | 'REJECTED', 'details': dict).
            
        Raises:
            ValueError: If volume_ton <= 0 or price_per_feresula <= 0.
        """
        pass

    def sell(self, date: str, symbol: str, volume_ton: float, price_per_feresula: float) -> dict:
        """
        Executes a simulated SELL order to liquidate inventory.
        
        Parameters:
            date (str): Execution trade date.
            symbol (str): ECX contract symbol.
            volume_ton (float): Desired volume to sell in metric tons.
            price_per_feresula (float): Unit price in ETB per feresula.
            
        Returns:
            dict: Execution status dictionary.
        """
        pass
```

---

#### Class: `QuantitativeBacktester`
Automates historical algorithmic strategy execution and computes portfolio risk analytics.

```python
class QuantitativeBacktester:
    """Backtests algorithmic trading rules over historical ECX datasets."""
    
    def __init__(self, data: pd.DataFrame, initial_capital: float = 1_000_000.0) -> None:
        self.data: pd.DataFrame = data
        self.initial_capital: float = initial_capital

    def run_strategy(self, strategy_type: str, symbol: str) -> tuple[pd.DataFrame, dict[str, float]]:
        """
        Executes strategy backtest.
        
        Parameters:
            strategy_type (str): 'ML_SIGNAL' | 'SMA_CROSSOVER' | 'RSI_REVERSION' | 'BUY_HOLD'.
            symbol (str): Target contract symbol.
            
        Returns:
            tuple:
                pd.DataFrame: Historical daily equity curve table.
                dict: Performance statistics:
                    - 'total_return_pct': float
                    - 'annualized_return_pct': float
                    - 'sharpe_ratio': float
                    - 'max_drawdown_pct': float
        """
        pass

    @staticmethod
    def calculate_sharpe_ratio(daily_returns: pd.Series, risk_free_rate: float = 0.07) -> float:
        """Computes annualized Sharpe ratio assuming 252 annual trading days."""
        pass

    @staticmethod
    def calculate_max_drawdown(equity_series: pd.Series) -> float:
        """Computes maximum peak-to-trough equity decline percentage."""
        pass
```

---

### 6.4 Package `src.models`

#### Class: `ModelEvaluator`
Computes standardized academic evaluation metrics.

```python
class ModelEvaluator:
    """Calculates regression and financial directional metrics."""
    
    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_base: np.ndarray | None = None) -> dict[str, float]:
        """
        Parameters:
            y_true (np.ndarray): Actual out-of-sample prices.
            y_pred (np.ndarray): Predicted prices.
            y_base (np.ndarray, optional): Current day base prices for directional evaluation.
            
        Returns:
            dict:
                'RMSE': float,
                'MAE': float,
                'MAPE (%)': float,
                'R2 Score': float,
                'Directional Accuracy (%)': float (if y_base provided)
        """
        pass
```

---

## 7. References (IEEE Standard)

- [1] I. Sommerville, *Software Engineering*, 10th ed. Boston, MA: Pearson, 2016.
- [2] B. Bruegge and A. H. Dutoit, *Object-Oriented Software Engineering Using UML, Patterns, and Java*, 3rd ed. Upper Saddle River, NJ: Prentice Hall, 2010.
- [3] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in *Proc. 22nd ACM SIGKDD Int. Conf. on Knowledge Discovery and Data Mining*, San Francisco, CA, USA, 2016, pp. 785–794.
- [4] E. Gamma, R. Helm, R. Johnson, and J. Vlissides, *Design Patterns: Elements of Reusable Object-Oriented Software*, Reading, MA: Addison-Wesley, 1994.
- [5] W. F. Sharpe, "The Sharpe Ratio," *Journal of Portfolio Management*, vol. 21, no. 1, pp. 49–58, 1994.
- [6] HiLCoE School of Computer Science and Technology, "Senior Project Documentation Guideline (Version 1.4.3)," HiLCoE Academic Guidelines, Addis Ababa, Ethiopia, 2024.

---

## 8. Annexes

### Annex A: Exception Handling Matrix
| Exception Class | Trigger Condition | System Handling Action |
| :--- | :--- | :--- |
| `InsufficientFundsException` | Total order cost (including $0.2\%$ fee) exceeds current liquid cash. | Reject order; return maximum affordable volume in metric tons. |
| `ZeroInventoryException` | Attempting to sell a contract symbol with zero accumulated tonnage. | Reject order; alert user with message: "No open inventory." |
| `InsufficientHistoryException` | Less than 20 historical trades available for requested lag generation. | Fall back to regional market average rolling metrics and log warning. |
| `ModelFileMissingException` | Target `.joblib` model weights file missing from `models/saved/`. | Re-train baseline Ridge model or alert user to run `train_models.py`. |
