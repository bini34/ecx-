# HiLCoE School of Computer Science and Technology
## Senior Project Deliverable 2: Software Requirements Analysis and Specification (SRS) Document

---

### Preliminary Pages

#### Title Page (Formatted according to HiLCoE Annex B)

```
================================================================================
MACHINE LEARNING-BASED COFFEE PRICE PREDICTION AND TRADING SIMULATION PLATFORM FOR ECX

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
1. **Definitions, Acronyms, and Abbreviations**
2. **Introduction / Overview**
   - 2.1 Purpose of the Document
   - 2.2 Scope of the System
   - 2.3 Document Organization
3. **Current System (Existing System)**
   - 3.1 Overview of Current ECX Coffee Trading System
   - 3.2 Business Workflows & Limitations of Existing Operations
   - 3.3 Identified Problem Statements & Drawbacks
4. **Proposed System Specification**
   - 4.1 System Function Definition
   - 4.2 Functional Requirements (Categorized by Subsystem)
   - 4.3 Non-Functional Requirements
   - 4.4 Proposed System Models (OOSE Models)
     - 4.4.1 Operational Scenarios
     - 4.4.2 Actor Catalog
     - 4.4.3 Use Case Diagram
     - 4.4.4 Detailed Use Case Specifications
     - 4.4.5 Analysis Object Model (Domain Class Model)
     - 4.4.6 Dynamic Behavioral Models (Sequence Diagrams)
5. **User Interface Architecture & Prototyping**
   - 5.1 Navigational Flow & Screen Hierarchy
   - 5.2 User Interface Mockups & Descriptions
6. **References (IEEE Standards)**
7. **Annexes**
   - Annex A: ECX Contract Code Parsing Dictionary
   - Annex B: Commodity Measurement Unit Conversion Standards

---

### 1. Definitions, Acronyms, and Abbreviations

- **ECX**: Ethiopia Commodity Exchange. Established in 2008 to create an efficient, transparent, and orderly marketing system for agricultural commodities.
- **Feresula**: Traditional Ethiopian agricultural unit of mass, legally standardized at exactly $17.0 \text{ kg}$ for coffee trading.
- **ETB**: Ethiopian Birr (national fiat currency).
- **Metric Ton**: International standard unit equivalent to $1,000 \text{ kg}$ or approximately $58.8235 \text{ Feresulas}$.
- **OOSE**: Object-Oriented Software Engineering.
- **SRS**: Software / System Requirements Specification.
- **SDD**: System Design Document.
- **ODD**: Object Design Document.
- **VWAP**: Volume-Weighted Average Price, defined as $\text{VWAP} = \frac{\sum (P_i \times V_i)}{\sum V_i}$.
- **RSI**: Relative Strength Index, a technical momentum oscillator measuring the speed and change of price movements.
- **SMA**: Simple Moving Average.
- **RMSE**: Root Mean Squared Error.
- **MAE**: Mean Absolute Error.
- **MAPE**: Mean Absolute Percentage Error.
- **Directional Accuracy**: The percentage of trades where the sign of predicted price change matches the actual market direction.
- **FX Liberalization**: Macroeconomic policy reform enacted by the National Bank of Ethiopia in July 2024 transitioning to a market-determined foreign exchange regime.

---

### 2. Introduction / Overview

#### 2.1 Purpose of the Document
This Software Requirements Analysis and Specification (SRS) document provides a rigorous, formal specification of the software requirements for the **Machine Learning-Based Coffee Price Prediction and Trading Simulation Platform for ECX**. It captures both user-level and technical requirements, provides Object-Oriented Software Engineering (OOSE) analysis models, defines external interfaces, and establishes the functional baseline against which the final software implementation will be evaluated and verified for the HiLCoE School of Computer Science & Technology capstone defense.

#### 2.2 Scope of the System
The platform is an intelligent quantitative software system engineered specifically for the Ethiopian coffee commodity market. It encompasses:
1. **ECX Domain Data Ingestion & Preprocessing**: Processing raw ECX transaction logs (2021 to 2026), handling regional origin parsing, grade classifications (Grade 1–5, BA, BB), processing distinctions (Washed vs. Unwashed), and unit conversions.
2. **Feature Engineering & Machine Learning Suite**: Generating multi-horizon lags, rolling statistical windows, market-wide composite VWAP indices, and training multiple machine learning algorithms (Ridge, Random Forest, XGBoost, and a fixed 50/25/25 Weighted Blend) designed to handle macroeconomic shifts.
3. **Paper Trading Simulation Cockpit**: Simulating live exchange order execution (BUY, SELL, HOLD), enforcing ECX transaction fee structures ($0.2\%$), tracking portfolio cash and commodity inventory balances.
4. **Algorithmic Strategy Backtesting**: Providing automated backtesting of quantitative rules (ML Signal, SMA Crossover 7/21, RSI Mean-Reversion, Buy & Hold) and outputting risk-adjusted metrics (Total Return, Annualized Return, Sharpe Ratio, Maximum Drawdown).
5. **Interactive Web Dashboard**: An interactive Streamlit visual platform allowing traders, researchers, and students to analyze historical dynamics, obtain real-time next-day forecasts, execute simulated orders, and inspect model explainability charts.

#### 2.3 Document Organization
The document is structured according to the HiLCoE Senior Project Documentation Guideline (Version 1.4.3). Section 3 analyzes the existing market scenario and its deficiencies. Section 4 provides the full proposed system specifications including functional requirements phrased as *"The system shall..."*, non-functional requirements, and OOSE models (Use Cases, Class Models, Sequence Diagrams). Section 5 details the User Interface hierarchy and prototype workflows. Section 6 provides IEEE-formatted references, followed by technical annexes.

---

### 3. Current System (Existing System)

#### 3.1 Overview of Current ECX Coffee Trading System
The Ethiopia Commodity Exchange (ECX) operates as the primary marketplace for Ethiopian agricultural produce. In the current operational paradigm:
- Coffee is graded by ECX certified laboratories (Grade 1 through 5, plus commercial and by-product grades) and deposited into designated regional warehouses (Addis Ababa, Hawassa, Jimma, Dire Dawa, Bonga, etc.).
- Electronic trading sessions occur at scheduled daily windows where certified exchange members place bids and offers via terminals or broker representatives.
- Daily market summaries are disseminated as end-of-day static PDF bulletins, SMS price alerts, or raw tabulated spreadsheets showing closing prices, quantities, and warehouse locations.

```
+-----------------------------------------------------------------------------------+
|                        CURRENT ECX INFORMATION FLOW                               |
|                                                                                   |
|  [Warehouses] ──► [Lab Grading] ──► [ECX Trading Floor] ──► [End-of-Day PDF/Excel]|
|                                                                    │              |
|                                                                    ▼              |
|                                                    [Manual Human Interpretation]  |
|                                                                    │              |
|                                                                    ▼              |
|                                                    [High Risk Real-Capital Trades]|
+-----------------------------------------------------------------------------------+
```

#### 3.2 Business Workflows & Limitations of Existing Operations
1. **Unintegrated Data Pipelines**: Raw transaction reports contain composite contract codes (e.g., `LWSD2`, `LUBPAA4`) that require manual decoding to identify processing type, origin, and grade.
2. **Absence of Quantitative Forecasting Tools**: Market participants (exporters, roasters, cooperative unions) rely predominantly on intuition, subjective opinions, or simplistic historical averages. They lack automated predictive models capable of projecting future price trajectories.
3. **High Financial Barrier to Entry & Education**: New market actors, university students, and independent traders cannot practice or evaluate quantitative trading strategies without risking millions of Ethiopian Birr in real capital.
4. **Vulnerability to Macroeconomic Shocks**: The Ethiopian coffee market experienced historic structural breaks, most notably the July 2024 foreign exchange liberalization where prices skyrocketed from $\sim 3,500 \text{ ETB}$ to over $12,000 \text{ ETB}$ per Feresula. Current actors have no algorithmic tools to isolate price momentum from structural inflation.

#### 3.3 Identified Problem Statements & Drawbacks
- **Information Asymmetry**: Large institutional exporters with floor brokers possess substantial information advantages over smallholder unions and domestic processors.
- **Lack of Simulated Risk-Free Environment**: There is no dedicated software platform simulating ECX lot sizes, warehouse fees, and trading rules for testing before committing capital.
- **Fragmented Metrics**: No existing software integrates price prediction, feature importance explanations, and portfolio backtesting in a unified visual dashboard.

---

### 4. Proposed System Specification

#### 4.1 System Function Definition
The proposed platform is an end-to-end quantitative analytics and simulation environment designed to address the drawbacks of the existing system. The platform is decomposed into four foundational software subsystems:
1. **Data Ingestion & Feature Engineering Subsystem**: Ingests, normalizes, parses contract codes, and computes time-series indicators.
2. **Machine Learning Predictive Subsystem**: Formulates relative-return targets, trains regression models, and outputs point forecasts with confidence bounds.
3. **Trading Simulation & Backtesting Subsystem**: Manages virtual cash, positions, transactions, fees, and evaluates historical strategy performance.
4. **User Interface & Visualization Subsystem**: Renders interactive controls, KPI scorecards, price charts, and portfolio monitoring tools.

---

#### 4.2 Functional Requirements

The functional requirements are formally articulated below using standard specification language:

##### 4.2.1 Module 1: Data Ingestion & Preprocessing Subsystem
- **FR-1.1**: The system shall ingest historical ECX transaction records stored in Excel (`.xlsx`) and CSV formats containing transaction date, contract symbol, description, closing price, volume, warehouse, and production year.
- **FR-1.2**: The system shall validate and clean data by identifying, handling, or interpolating missing records and eliminating corrupt transaction logs.
- **FR-1.3**: The system shall decompose raw contract descriptions into domain-specific attributes:
  - `Processing Type`: Washed vs. Unwashed.
  - `Origin Region`: Standardized to 18 geographic coffee regions (e.g., Sidama, Yirgachefe, Guji, Jimma, Addis Ababa).
  - `Grade`: Graded $1, 2, 3, 4, 5, \text{BA}, \text{BB}$.
  - `By-Product Flag`: Boolean identifier for secondary derivatives.
- **FR-1.4**: The system shall execute standard unit conversions:
  - Convert volume from Metric Tons to Feresulas: $\text{Volume (Feresulas)} = \text{Volume (Tons)} \times \left(\frac{1000}{17}\right)$.
  - Calculate price per kilogram: $\text{Price per kg} = \frac{\text{Closing Price Birr}}{17.0}$.
  - Compute total transaction value: $\text{Value (ETB)} = \text{Closing Price Birr} \times \text{Volume (Feresulas)}$.

##### 4.2.2 Module 2: Feature Engineering & Market Index Subsystem
- **FR-2.1**: The system shall compute an ECX Daily Market Composite Volume-Weighted Average Price (VWAP) index across all active contracts on each trading day.
- **FR-2.2**: The system shall calculate multi-period price lag features ($t-1, t-2, t-3, t-5, t-10, t-20$) for each contract symbol.
- **FR-2.3**: The system shall generate rolling statistical metrics over 7-day, 14-day, and 30-day windows (rolling mean, rolling standard deviation / volatility, rolling minimum, and rolling maximum).
- **FR-2.4**: The system shall compute technical indicators including the 14-day Relative Strength Index (RSI), 1-day percentage returns, 5-day percentage returns, and 10-day momentum.
- **FR-2.5**: The system shall formulate the prediction target as a stationary relative-return ratio ($\frac{P_{t+1}}{P_t}$) to overcome out-of-sample tree extrapolation failure under structural economic inflation.

##### 4.2.3 Module 3: Machine Learning Model Benchmarking & Inference
- **FR-3.1**: The system shall split data chronologically into a training set (2021–2024) and an out-of-sample testing set (2025–2026) to prevent temporal data leakage.
- **FR-3.2**: The system shall train and persist benchmark predictive models including:
  - Ridge Regression Baseline ($L_2$ regularization).
  - Random Forest Regressor (Ensemble averaging).
  - Extreme Gradient Boosting (XGBoost) Regressor.
  - Hybrid Weighted Blend (50% Ridge + 25% RF + 25% XGB) combining linear and non-linear learners.
- **FR-3.3**: The system shall calculate and display academic performance metrics for every model: Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), Mean Absolute Percentage Error (MAPE), Coefficient of Determination ($R^2$), and Directional Accuracy (\%).
- **FR-3.4**: The system shall provide feature importance rankings (SHAP/Gain) identifying the top market drivers of coffee price variation.
- **FR-3.5**: The system shall generate interactive next-day price forecasts given user-specified contract parameters.

##### 4.2.4 Module 4: Paper Trading Simulation Engine
- **FR-4.1**: The system shall initialize a virtual trading portfolio with a default capital balance of $1,000,000 \text{ ETB}$.
- **FR-4.2**: The system shall accept user-submitted simulated orders: BUY, SELL, or HOLD for selected ECX symbols.
- **FR-4.3**: The system shall validate order affordability, preventing execution if required capital (including fees) exceeds available cash.
- **FR-4.4**: The system shall enforce ECX exchange transaction fees of $0.2\%$ on each executed trade value.
- **FR-4.5**: The system shall maintain an active portfolio position table recording open contract symbols, accumulated tonnage, and weighted average purchase price.
- **FR-4.6**: The system shall log every executed trade into an auditable transaction history log with timestamp, action, volume, executed price, fee paid, and post-trade cash balance.
- **FR-4.7**: The system shall dynamically compute total portfolio valuation combining liquid cash and marked-to-market coffee inventory.

##### 4.2.5 Module 5: Quantitative Strategy Backtesting Engine
- **FR-5.1**: The system shall execute automated historical backtesting across four distinct quantitative strategies:
  - **Strategy A: ML Signal Strategy** (Buy when predicted return $> +1\%$, Sell when predicted return $< -1\%$).
  - **Strategy B: SMA Crossover Strategy** (Fast 7-day MA crossing Slow 21-day MA).
  - **Strategy C: RSI Mean-Reversion Strategy** (Buy when RSI $< 35$, Sell when RSI $> 70$).
  - **Strategy D: Buy & Hold Benchmark** (Full initial allocation held through period).
- **FR-5.2**: The system shall generate comparative backtest equity curves over time.
- **FR-5.3**: The system shall calculate risk and performance statistics: Cumulative Return (\%), Annualized Return (\%), Maximum Drawdown (\%), and Sharpe Ratio (assuming risk-free rate $= 7\%$).

##### 4.2.6 Module 6: User Interface & Reporting Subsystem
- **FR-6.1**: The system shall present an interactive multi-page web application featuring:
  - Page 1: Market Overview & KPIs.
  - Page 2: Origin & Quality Grade Deep Dive.
  - Page 3: ML Price Prediction Engine.
  - Page 4: Simulated Trading Cockpit.
  - Page 5: Quantitative Strategy Backtesting.
  - Page 6: Academic Thesis Guide & Team Documentation.
- **FR-6.2**: The system shall provide interactive filtering by Date Range, Coffee Origin, Processing Type, and Grade.
- **FR-6.3**: The system shall render high-resolution Plotly interactive visualizations with hover tooltips and dynamic zooming.

---

#### 4.3 Non-Functional Requirements

##### 4.3.1 Performance Requirements
- **NFR-1 (Inference Latency)**: The machine learning inference engine shall return point predictions in under $500 \text{ ms}$ upon user parameter selection.
- **NFR-2 (Data Loading & Caching)**: The web dashboard shall utilize in-memory data caching (`@st.cache_data`) to achieve subsequent page render times under $1.5 \text{ seconds}$.
- **NFR-3 (Backtesting Throughput)**: The backtesting engine shall simulate a 500-day historical strategy run across $10,000+$ data points in under $3 \text{ seconds}$.

##### 4.3.2 Usability & User Experience
- **NFR-4 (Ease of Navigation)**: The UI shall feature a persistent sidebar navigation menu, clear metric scorecards, and formatted currency labels (`ETB / Feresula`).
- **NFR-5 (Self-Explanatory Guidance)**: All quantitative indicators (RSI, VWAP, Sharpe Ratio) shall include informative captions, formulas, and domain explanations for novice users.

##### 4.3.3 Reliability & Robustness
- **NFR-6 (Fault Tolerance)**: Missing historical values or infrequent contract trade dates shall not crash the prediction engine; the system shall safely fall back to regional averages or zero-fill indicators.
- **NFR-7 (Mathematical Invariant Preservation)**: Portfolio cash and inventory values shall satisfy conservation of value: $\text{Cash}_{t+1} + \text{InventoryValue}_{t+1} = \text{Valuation}_t - \text{Fee}$.

##### 4.3.4 Maintainability & Modularity
- **NFR-8 (OOSE Separation of Concerns)**: The codebase shall strictly decouple data preprocessing (`src/data_preprocessing.py`), feature generation (`src/feature_engineering.py`), model training (`src/models/train_models.py`), and execution logic (`src/simulation/trading_engine.py`).
- **NFR-9 (Reproducibility)**: All stochastic machine learning operations shall accept explicit random seeds (`random_state=42`) to guarantee identical research replication.

##### 4.3.5 Portability & Compatibility
- **NFR-10 (Operating System Independence)**: The software shall run without code modifications on Windows, macOS, and Linux platforms operating Python 3.10 or higher.

---

#### 4.4 Proposed System Models (OOSE Analysis Models)

##### 4.4.1 Operational Scenarios

###### Scenario 1: Coffee Exporter Forecasts Price for Sidama Grade 2
- **Actor**: Coffee Exporter / Market Analyst.
- **Flow**:
  1. The analyst opens the platform web dashboard and navigates to the **ML Price Prediction Engine**.
  2. The analyst selects Origin = "Sidama", Processing = "Washed", Grade = "2", and enters recent volume.
  3. The platform extracts the latest feature vector and queries the fixed-weight blend (50/25/25) model.
  4. The platform displays the predicted next-day closing price (e.g., $13,450 \text{ ETB/Feresula}$), expected price percentage change ($+1.8\%$), and historical actual vs. predicted trendline.
  5. The analyst exports the forecast for morning procurement decision-making.

###### Scenario 2: Student Trader Executes a Simulated Paper Trade
- **Actor**: Student / Aspiring Trader.
- **Flow**:
  1. The user logs into the **Simulated Trading Cockpit** with an initial balance of $1,000,000 \text{ ETB}$.
  2. The user inspects live market quotes, selects symbol `LUBPAA2`, specifies a volume of $5.0 \text{ Tons}$, and clicks **Execute BUY Order**.
  3. The simulator verifies that total cost ($5.0 \times 58.82 \times \text{Price} + 0.2\% \text{ fee}$) does not exceed available cash.
  4. The simulator deducts cash, updates inventory positions, logs the transaction in the trade ledger, and updates the real-time equity curve.

---

##### 4.4.2 Actor Catalog
1. **Coffee Trader / Broker**: Uses price projections to time buy/sell orders and test hedging ideas.
2. **Agricultural Market Analyst / Policymaker**: Studies regional price spreads, quality grade premiums, and macroeconomic impacts (such as the 2024 FX reform).
3. **Student / Quantitative Researcher**: Tests algorithmic trading strategies, evaluates machine learning models, and studies financial backtesting.
4. **System Administrator**: Ingests new raw ECX data files and triggers automated model retraining pipelines.

---

##### 4.4.3 Use Case Diagram

```mermaid
flowchart LR
    ActorTrader["Coffee Trader / User"]
    ActorAnalyst["Market Analyst"]
    ActorAdmin["System Administrator"]

    subgraph Platform["ECX Coffee Price Prediction & Trading Platform"]
        UC1["UC-01: View Market Overview & Historical KPIs"]
        UC2["UC-02: Explore Origin & Grade Price Dynamics"]
        UC3["UC-03: Generate Next-Day ML Price Forecast"]
        UC4["UC-04: Inspect Feature Importance & Model Metrics"]
        UC5["UC-05: Execute Simulated Buy/Sell Trade"]
        UC6["UC-06: View Virtual Portfolio & Trade History"]
        UC7["UC-07: Run Quantitative Strategy Backtest"]
        UC8["UC-08: Ingest Raw Data & Retrain ML Models"]
    end

    ActorTrader --> UC1
    ActorTrader --> UC3
    ActorTrader --> UC5
    ActorTrader --> UC6
    ActorTrader --> UC7

    ActorAnalyst --> UC1
    ActorAnalyst --> UC2
    ActorAnalyst --> UC3
    ActorAnalyst --> UC4
    ActorAnalyst --> UC7

    ActorAdmin --> UC8
```

---

##### 4.4.4 Detailed Use Case Specifications

###### Use Case UC-03: Generate Next-Day ML Price Forecast
- **Use Case ID**: UC-03
- **Use Case Name**: Generate Next-Day ML Price Forecast
- **Primary Actor**: Coffee Trader / Market Analyst
- **Preconditions**: Cleaned and feature-engineered dataset is loaded; serialized models exist in `models/saved/`.
- **Main Flow of Events**:
  1. Actor navigates to the "🔮 ML Price Prediction Engine" tab.
  2. Actor selects target parameters: Coffee Symbol, Origin Region, Quality Grade, and Processing Method.
  3. Actor specifies candidate model (Ridge, Random Forest, XGBoost, or Fixed-weight blend (50/25/25)).
  4. System retrieves latest historical price lags and rolling statistical indicators for selected symbol.
  5. System executes model inference pipeline.
  6. System displays the forecast price per Feresula, price per kilogram, and directional movement indicator ($\uparrow$ or $\downarrow$).
  7. System renders the historical actual prices alongside model predictions.
- **Alternative Flow**:
  - *4a. Insufficient trading history for selected symbol*: System displays a notice indicating that the symbol has fewer than 20 historical trades, applies regional aggregate lags, and flags lower confidence on the forecast.
- **Postconditions**: Prediction is logged and visualized on screen.

###### Use Case UC-05: Execute Simulated Buy/Sell Trade
- **Use Case ID**: UC-05
- **Use Case Name**: Execute Simulated Buy/Sell Trade
- **Primary Actor**: Coffee Trader / Student
- **Preconditions**: Simulator session state initialized with cash balance $> 0$.
- **Main Flow of Events**:
  1. Actor navigates to the "💼 Simulated Trading Cockpit" tab.
  2. Actor selects trade action: BUY or SELL.
  3. Actor selects coffee contract symbol and inputs desired volume in Metric Tons.
  4. System retrieves current market closing price and computes required capital:
     $$\text{Total Cost} = (\text{Volume} \times 58.8235 \times \text{Price}) \times (1 + 0.002)$$
  5. Actor confirms execution by clicking the submit button.
  6. System verifies sufficient cash (for BUY) or sufficient open inventory (for SELL).
  7. System executes order, deducts/credits cash balance, updates position ledger, and appends trade record.
  8. System displays success confirmation and refreshed portfolio valuation.
- **Alternative Flow**:
  - *6a. Insufficient cash balance*: System rejects order and prompts the user with the maximum affordable volume.
  - *6b. Attempting to sell nonexistent inventory*: System rejects order with message: "No open position for selected symbol."
- **Postconditions**: Portfolio state updated and persisted in active session memory.

---

##### 4.4.5 Analysis Object Model (Domain Class Model)

```mermaid
classDiagram
    class CommodityContract {
        +String symbol
        +String description
        +String origin
        +String processingType
        +String grade
        +Boolean isByProduct
        +getDetails()
    }

    class MarketTransaction {
        +Date tradeDate
        +Float closingPriceBirr
        +Float volumeTon
        +Float volumeFeresula
        +Float tradeValueBirr
        +String warehouse
        +computePerKgPrice()
    }

    class MLForecastEngine {
        +List featureCols
        +Object trainedModel
        +predictNextDayPrice(featureVector) Float
        +calculateMetrics(yTrue, yPred) Dict
        +getFeatureImportances() Dict
    }

    class ECXTradingSimulator {
        +Float initialCash
        +Float cash
        +Float transactionFeePct
        +buy(date, symbol, volumeTon, price) Dict
        +sell(date, symbol, volumeTon, price) Dict
        +getPortfolioValuation(currentPrices) Float
    }

    class Position {
        +String symbol
        +Float volumeTon
        +Float avgPricePerFeresula
        +getMarketValue(currentPrice) Float
    }

    class TradeRecord {
        +String date
        +String action
        +String symbol
        +Float volumeTon
        +Float priceFeresula
        +Float tradeValue
        +Float fee
        +Float postTradeCash
    }

    class QuantitativeBacktester {
        +runBacktest(strategyName, symbol, lookback) DataFrame
        +calculateSharpeRatio(equityCurve) Float
        +calculateMaxDrawdown(equityCurve) Float
    }

    CommodityContract "1" -- "*" MarketTransaction : traded as
    MarketTransaction "*" -- "1" MLForecastEngine : trains
    ECXTradingSimulator "1" *-- "*" Position : holds
    ECXTradingSimulator "1" *-- "*" TradeRecord : logs
    QuantitativeBacktester ..> ECXTradingSimulator : utilizes
    QuantitativeBacktester ..> MLForecastEngine : signals from
```

---

##### 4.4.6 Dynamic Behavioral Models (Sequence Diagrams)

###### Sequence Diagram 1: Automated ML Price Forecasting Flow

```mermaid
sequenceDiagram
    autonumber
    actor User as Market Analyst
    participant UI as Streamlit Dashboard
    participant FeatureMgr as Feature Pipeline
    participant Model as ML Ensemble Model
    participant DB as Feature Dataset (CSV)

    User->>UI: Selects Symbol "LWSD2" & clicks "Run Forecast"
    UI->>DB: Query latest historical records for "LWSD2"
    DB-->>UI: Return historical price series
    UI->>FeatureMgr: generate_live_features(historicalSeries)
    FeatureMgr->>FeatureMgr: Compute Lags (1, 2, 3, 5, 10, 20)
    FeatureMgr->>FeatureMgr: Compute 7/14/30d Rolling Mean, Std, RSI-14
    FeatureMgr-->>UI: Return 1D Feature Vector
    UI->>Model: predict(FeatureVector)
    Model-->>UI: Return Predicted Relative Ratio & Price (ETB)
    UI->>UI: Format metrics, directional arrows, and Plotly chart
    UI-->>User: Display interactive forecast card & charts
```

###### Sequence Diagram 2: Paper Trading Order Execution Flow

```mermaid
sequenceDiagram
    autonumber
    actor Trader as Student Trader
    participant UI as Streamlit Web App
    participant Engine as ECXTradingSimulator
    participant Ledger as Trade History Ledger

    Trader->>UI: Selects "BUY", Symbol="LUBPAA2", Volume=5.0 Tons
    UI->>Engine: buy(date, "LUBPAA2", 5.0, currentPrice)
    Engine->>Engine: Calculate Feresulas = 5.0 * 58.8235
    Engine->>Engine: Calculate Cost = Feresulas * Price
    Engine->>Engine: Calculate Fee = Cost * 0.002
    alt Total Required Cost <= Available Cash
        Engine->>Engine: Deduct Cash (Cost + Fee)
        Engine->>Engine: Update Position (Accumulate Volume & Recalculate Avg Price)
        Engine->>Ledger: Append TradeRecord
        Ledger-->>Engine: Confirm Logged
        Engine-->>UI: Return Status "EXECUTED" with Trade Details
        UI-->>Trader: Display Success Alert, Updated Cash & Position Table
    else Total Required Cost > Available Cash
        Engine-->>UI: Return Status "REJECTED" (Insufficient Cash)
        UI-->>Trader: Display Warning with Max Affordable Volume
    end
```

---

### 5. User Interface Architecture & Prototyping

#### 5.1 Navigational Flow & Screen Hierarchy
The platform user interface is built on a responsive Streamlit framework. Navigation is mediated via a persistent sidebar hierarchy:

```
[Main Navigation Sidebar]
   ├── 📊 1. Market Overview & KPIs
   │     ├── Total Transactions, Volume, Turnover Scorecards
   │     ├── Multi-year ECX Price Trajectory (2021-2026)
   │     └── Monthly Price Seasonality Chart
   ├── 🗺️ 2. Origin & Quality Deep Dive
   │     ├── Origin Price Comparison (Sidama, Yirgachefe, Guji, etc.)
   │     ├── Washed vs. Unwashed Quality Premium Boxplot
   │     └── Grade Hierarchy Distribution (Grade 1 through 5)
   ├── 🔮 3. ML Price Prediction Engine
   │     ├── Real-time Contract Parameter Inputs
   │     ├── Point Forecast & Directional Indicator (ETB / Feresula)
   │     ├── Out-of-Sample Actual vs. Predicted Visualizer
   │     └── XGBoost Feature Importance Bar Chart
   ├── 💼 4. Simulated Trading Cockpit
   │     ├── Portfolio Overview: Liquid Cash, Inventory Value, Total Equity
   │     ├── Order Placement Form (Action, Symbol, Volume in Tons)
   │     ├── Open Positions Inventory Table
   │     └── Complete Auditable Trade Execution Log
   ├── 📈 5. Quantitative Strategy Backtesting
   │     ├── Strategy Selector (ML Signal, SMA Crossover, RSI, Buy & Hold)
   │     ├── Comparative Equity Curves Chart
   │     └── Performance Metrics: Total Return, Annualized Return, Sharpe, Drawdown
   └── 🎓 6. Academic Thesis Guide & Team
         ├── Group Task Allocation Matrix (4 Students)
         ├── HiLCoE OOSE Chapter Organization
         └── Publication-grade Research Visualizations Gallery
```

#### 5.2 User Interface Mockups & Descriptions
- **Screen 1 (Executive KPI Cards)**: Displays four primary market metrics:
  - *Total Processed Records*: `14,571 Transactions`
  - *Average Market Price*: `5,178.49 ETB / Feresula`
  - *Cumulative Traded Volume*: `298,715 Metric Tons`
  - *Total Market Turnover*: `85.03 Billion ETB`
- **Screen 2 (Interactive Order Placement)**: Contains a two-column interactive layout:
  - Left Column: Dropdowns for Action (BUY/SELL), Symbol selection, and a numeric slider for Volume (0.1 to 50.0 Tons).
  - Right Column: Dynamic order estimate preview showing calculated Feresulas, estimated trade cost, $0.2\%$ exchange fee, and remaining cash balance before final confirmation.

---

### 6. References (IEEE Standard)

- [1] Ethiopia Commodity Exchange (ECX), "ECX Coffee Quality Grading and Trading Rules Manual," ECX Technical Publication, Addis Ababa, Ethiopia, 2021.
- [2] National Bank of Ethiopia, "Establishment of a Foreign Exchange Market Regime Directive No. FXD/01/2024," National Bank of Ethiopia, Addis Ababa, Jul. 2024.
- [3] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in *Proc. 22nd ACM SIGKDD Int. Conf. on Knowledge Discovery and Data Mining*, San Francisco, CA, USA, 2016, pp. 785–794.
- [4] L. Breiman, "Random Forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, Oct. 2001.
- [5] A. E. Hoerl and R. W. Kennard, "Ridge Regression: Biased Estimation for Nonorthogonal Problems," *Technometrics*, vol. 12, no. 1, pp. 55–67, Feb. 1970.
- [6] J. W. Wilder, *New Concepts in Technical Trading Systems*, Greensboro, NC: Trend Research, 1978.
- [7] W. F. Sharpe, "The Sharpe Ratio," *Journal of Portfolio Management*, vol. 21, no. 1, pp. 49–58, 1994.
- [8] I. Jacobson, M. Christerson, P. Jonsson, and G. Overgaard, *Object-Oriented Software Engineering: A Use Case Driven Approach*, New York, NY: ACM Press / Addison-Wesley, 1992.
- [9] HiLCoE School of Computer Science and Technology, "Senior Project Documentation Guideline (Version 1.4.3)," HiLCoE Academic Guidelines, Addis Ababa, Ethiopia, 2024.

---

### 7. Annexes

#### Annex A: ECX Contract Symbol Decomposition Dictionary
| ECX Symbol Pattern | Description | Processing | Origin Region | Quality Grade |
| :--- | :--- | :--- | :--- | :--- |
| `LWSD[1-5]` | Local Washed Sidama Grade 1–5 | Washed | Sidama | 1, 2, 3, 4, 5 |
| `LWYC[1-5]` | Local Washed Yirgachefe Grade 1–5 | Washed | Yirgachefe | 1, 2, 3, 4, 5 |
| `LUJM[1-5]` | Local Unwashed Jimma Grade 1–5 | Unwashed | Jimma | 1, 2, 3, 4, 5 |
| `LUBPAA[1-5]` | Local Unwashed By-Product Addis | Unwashed | Addis Ababa | 1, 2, 3, 4, 5 |
| `LUBPDD[1-5]` | Local Unwashed By-Product Dire Dawa | Unwashed | Dire Dawa | 1, 2, 3, 4, 5 |
| `LUGJ[1-5]` | Local Unwashed Guji Grade 1–5 | Unwashed | Guji | 1, 2, 3, 4, 5 |

#### Annex B: Commodity Measurement Unit Standards
- $1 \text{ Feresula} \equiv 17.0 \text{ Kilograms}$
- $1 \text{ Metric Ton} \equiv 1,000.0 \text{ Kilograms}$
- $1 \text{ Metric Ton} = \frac{1000}{17} \approx 58.823529 \text{ Feresulas}$
- $\text{Price per Kilogram} = \frac{\text{Closing Price in ETB}}{17.0}$
- $\text{Exchange Transaction Fee} = \text{Total Trade Value (ETB)} \times 0.002$ ($0.2\%$)
