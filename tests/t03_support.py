"""Explicit synthetic unit dependencies for migrated historical consumer fixtures.

Actual trusted serialization/positive inference is tested separately in
test_backtest_preparation. These deterministic Mock services are not artifacts,
production models, forecasts or empirical trading results.
"""
import json
import hashlib
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.data_preprocessing import build_daily_observations
from src.models.inference import InferenceService
from src.target_preparation import MODEL_INPUT_COLUMNS
from src.simulation.backtest_data import BacktestSource
from src.simulation.trading_engine import ECXTradingSimulator


def source_for_prices(prices,symbol='FIXTURE',warehouse='W1',year=2013,*,start='2023-01-01'):
    prices=np.asarray(prices,dtype=float);start=pd.Timestamp(start)
    dates=pd.date_range(start.to_pydatetime()-timedelta(days=50),periods=50+len(prices))
    values=np.r_[np.full(50,prices[0]),prices]
    raw=pd.DataFrame({'Trade Date':dates,'Commodity Name':'Coffee','Description':'Local Washed Sidama 2',
        'Symbol':symbol,'Closing Price Birr per feresula':values,'Trade Volume in Ton':2.,
        'Warehouse':warehouse,'Production Year':year})
    digest=hashlib.sha256(raw.to_csv(index=False).encode()).hexdigest()
    daily=build_daily_observations(raw,source_sha256=digest)[0]
    return BacktestSource.synthetic_validation(daily)


def signal_service(source,*,start='2023-01-01',mode='alternating'):
    service=Mock(spec=InferenceService);service.namespace='synthetic';service.family='ridge';service.model_id='ridge'
    service.dataset=source.dataset_contract
    service.loaded=SimpleNamespace(manifest=dict(training=dict(cutoff=start,
        target_date_range=['2021-01-01',(pd.Timestamp(start).to_pydatetime()-timedelta(days=1)).date().isoformat()])))
    def predict(request,features):
        assert len(features)==1 and list(features)==list(MODEL_INPUT_COLUMNS)
        index=(pd.Timestamp(request['as_of'])-pd.Timestamp(start)).days
        direction=.02 if mode=='buy' or (index//7)%2==0 else -.02
        price=float(features.closing_price_birr.iloc[0]);pred=price*(1+direction)
        return dict(status='available',code=None,reason=None,pred_price=pred,pred_return=(pred-price)/price,
            pred_change=pred-price,signal=None,confidence=None,prediction_interval=None,namespace='synthetic',
            instrument_id=request['instrument_id'],observation_id=request['observation_id'],as_of=pd.Timestamp(request['as_of']).date().isoformat(),
            model_id='ridge',model_version='unit-dependency-mock',provenance={'scope':'explicit synthetic dependency mock'})
    service.predict.side_effect=predict
    return service


def reference_ml(source,service,threshold=.01,*,start='2023-01-01',epsilon=0.):
    """Independent decision/next-event loop; accounting exclusively uses T01/T02."""
    key=source.resolve(source.instruments().instrument_id.iloc[0])
    rows=source.observations(key,start)
    sim=ECXTradingSimulator(allowed_symbols={key});previous=0;held=0
    for i in range(len(rows)-1):
        row=rows.iloc[i];next_row=rows.iloc[i+1]
        prediction=source.snapshot(row.observation_id,service=service,model_id='ridge').prediction
        if prediction['status']!='available':continue
        value=prediction['pred_return'];position=sim.positions.get(key,{}).get('volume_ton',0.)
        if position>0:held+=1
        if value>threshold and previous<=0 and position==0:
            quantity=(sim.cash/(1+sim.transaction_fee_pct)/(row.closing_price_birr+epsilon))/sim.TON_TO_FERESULA
            if quantity>=.1:sim.buy(next_row.trade_date,key,quantity,next_row.closing_price_birr);previous=1;held=0
        elif value < -threshold and previous>=0 and position>0 and held>=5:
            sim.sell(next_row.trade_date,key,position,next_row.closing_price_birr);previous=-1;held=0
    return sim,key
