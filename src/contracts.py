"""Small descriptive B01 references, reusing established domain contracts.

References are metadata, not authenticity approvals or alternative validators.
M05 verifies artifacts; D03-D06 validate identities/data; P01 validates forecast
eligibility. These types neither build features nor implement an inference API.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING,Literal,Protocol,TypedDict

from src.data_preprocessing import IDENTITY_COLUMNS
from src.target_preparation import MODEL_INPUT_COLUMNS,CATEGORICAL_INPUTS
from src.feature_engineering import CUTOFF

if TYPE_CHECKING:
    from src.models.artifacts import TrustApproval
    import pandas as pd

INSTRUMENT_COLUMNS=tuple(IDENTITY_COLUMNS[1:])
OBSERVATION_COLUMNS=tuple(IDENTITY_COLUMNS)
FEATURE_COLUMNS=MODEL_INPUT_COLUMNS
PREDICTION_CUTOFF=CUTOFF


@dataclass(frozen=True)
class DatasetReference:
    path:Path
    namespace:Literal['legacy','candidate','production']
    version:str|None=None
    schema_version:str|None=None
    # Loading/validation stays with the established format-specific loader.


@dataclass(frozen=True)
class ArtifactReference:
    store_path:Path
    version:str
    namespace:Literal['synthetic','production']
    trust:'TrustApproval|None'=None
    manifest_path:Path|None=None
    selected_features:tuple[str,...]|None=None
    # Keep the original path: M05 must reject symlinks before normalization.


class PredictionRequest(TypedDict,total=False):
    instrument_id:str
    observation_id:str
    as_of:str
    requested_model:str
    dataset:DatasetReference
    artifact:ArtifactReference
    feature_observation_date:str
    feature_instrument_id:str
    feature_observation_id:str
    history_observations:int
    feature_eligible:bool
    prediction_cutoff:str
    price_units:str


class PredictionResult(TypedDict,total=False):
    status:str
    code:str|None
    reason:str|None
    pred_price:float|None
    pred_return:float|None
    signal:str|None
    confidence:float|None
    prediction_interval:object|None
    instrument_id:str
    observation_id:str
    as_of:str
    current_price:float|None
    raw_model_output:float|None
    pred_change:float|None
    pred_price_per_kg:float|None
    model_id:str
    model_family:str
    model_version:str
    dataset_version:str
    target_type:str
    target_semantics:str
    price_units:str
    namespace:str
    provenance:dict


class ExecutionLedger(Protocol):
    cash:float
    transaction_fee_pct:float
    TON_TO_FERESULA:float
    positions:dict
    trade_history:list[dict]

    def buy(self,date,symbol:str,volume_ton:float,price_per_feresula:float)->dict:...
    def sell(self,date,symbol:str,volume_ton:float,price_per_feresula:float)->dict:...
    def get_portfolio_valuation(self,current_prices:dict)->float:...


class SimulationInput(TypedDict,total=False):
    observations:'pd.DataFrame'
    target_symbol:str
    initial_capital:float
    start_date:str|None


class SimulationResult(TypedDict,total=False):
    status:str
    reason:str
    ml_status:PredictionResult
    equity_df:'pd.DataFrame'
    stats:dict
    ml_trades:int|None
    sma_trades:int|None
    rsi_trades:int|None
    start_date:str|None
    window_rows:int
