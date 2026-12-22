"""T03 causal, instrument-specific preparation; future outcomes stay separate.

D06 is the production source. Synthetic fixtures must opt into a separate
namespace. No model discovery, fitting, activation, price filling or execution.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_preprocessing import CANDIDATE_COLUMNS
from src.dataset_pipeline import load_versioned_dataset
from src.feature_engineering import engineer_features, compute_rsi, CUTOFF
from src.target_preparation import MODEL_INPUT_COLUMNS, select_model_inputs
from src.models.temporal_validation import load_validation_dataset
from src.models.artifacts import d06_dataset_contract
from src.models.inference import InferenceService, FixedBlendService, request_from_observation, unavailable
from src.models.prediction_availability import PredictionUnavailable, NO_MODEL_REASON
from src.paths import PATHS


class BacktestDataError(ValueError):
    def __init__(self,code,reason):super().__init__(reason);self.code=code


def canonical_instrument(symbol,warehouse,production_year):
    return json.dumps([symbol,warehouse,int(production_year)],ensure_ascii=False,separators=(',',':'))


@dataclass(frozen=True)
class DecisionSnapshot:
    observation_id:str
    instrument_id:str
    observation_date:str
    dataset_version:str
    as_of:str
    availability:str
    current_price:float|None
    source_record_ids:str
    feature_eligible:bool
    eligibility:dict
    signal_eligibility:dict
    indicators:dict
    features:dict
    prediction:dict


class BacktestSource:
    def __init__(self,daily,*,namespace,dataset_contract,features=None,evaluation=None):
        if namespace not in ('production','synthetic'):
            raise BacktestDataError('incompatible_source','Explicit production or synthetic provenance required.')
        missing=set(CANDIDATE_COLUMNS)-set(daily)
        if missing:
            raise BacktestDataError('incompatible_source','D03 daily schema/lineage required: '+','.join(sorted(missing)))
        # Project before D04: unrelated caller fields (including future labels)
        # cannot become indicators, model features or decision metadata.
        clean=daily.loc[:,CANDIDATE_COLUMNS].copy(deep=True)
        if clean.trade_date.map(lambda v:isinstance(v,(bool,int,float,np.number))).any():
            raise BacktestDataError('invalid_chronology','Numeric timestamps are not observation dates.')
        dates=pd.to_datetime(clean.trade_date,errors='raise')
        if not dates.equals(dates.sort_values(kind='stable')):
            raise BacktestDataError('invalid_chronology','Observations must be chronological; no hidden sorting of malformed input.')
        expected=[json.dumps([pd.Timestamp(r.trade_date).date().isoformat(),r.symbol,r.warehouse,int(r.production_year)],
            ensure_ascii=False,separators=(',',':')) for r in clean.itertuples()]
        if clean.observation_id.tolist()!=expected:
            raise BacktestDataError('invalid_identity','Observation identity differs from the approved four-key identity.')
        seen=set()
        for r in clean.itertuples():
            try:lineage=json.loads(r.source_record_ids)
            except (ValueError,TypeError) as exc:raise BacktestDataError('invalid_lineage','Source row lineage is invalid.') from exc
            if (not lineage or not all(isinstance(x,str) and x.strip() for x in lineage)
                    or len(lineage)!=r.source_count or len(set(lineage))!=len(lineage) or seen.intersection(lineage)):
                raise BacktestDataError('invalid_lineage','Every source contribution requires an explicit unique row identifier.')
            seen.update(lineage)
        try:derived=engineer_features(clean)
        except (TypeError,ValueError) as exc:raise BacktestDataError('invalid_observations',str(exc)) from exc
        if features is not None:
            fields=list(MODEL_INPUT_COLUMNS)+['instrument_id','observation_id','trade_date','feature_eligible','history_observations']
            try:pd.testing.assert_frame_equal(derived[fields],features[fields],check_exact=True,check_dtype=False)
            except (AssertionError,KeyError) as exc:raise BacktestDataError('incompatible_features','Stored features differ from the approved causal preparation.') from exc
        self.namespace=namespace
        self.dataset_contract=json.loads(json.dumps(dataset_contract))
        self.dataset_version=self.dataset_contract['dataset_version']
        self._features=derived
        # Only evaluation consumers can request these fields. Decisions never see
        # labels, successors or realized horizon metadata.
        self._evaluation=None if evaluation is None else evaluation.copy(deep=True)
        groups=[]
        for _,g in derived.groupby('instrument_id',sort=False):
            g=g.copy();price=g.closing_price_birr
            # Full observed windows: distinct from ML's prior-30 eligibility.
            g['sma_7']=price.rolling(7,min_periods=7).mean()
            g['sma_21']=price.rolling(21,min_periods=21).mean()
            g['strategy_rsi']=compute_rsi(price)
            groups.append(g)
        self._rows=pd.concat(groups,ignore_index=True).sort_values(['trade_date','instrument_id']).reset_index(drop=True) if groups else derived.copy()
        self._inventory=derived[['instrument_id','symbol','warehouse','production_year']].drop_duplicates().reset_index(drop=True)
        self._locations={value:i for i,value in enumerate(self._rows.observation_id)}
        self._next={}
        for _,g in self._rows.groupby('instrument_id',sort=False):
            indices=g.index.tolist()
            self._next.update({a:b for a,b in zip(indices,indices[1:])})

    @classmethod
    def from_d06(cls,folder=PATHS.approved_dataset):
        try:
            targets,manifest,checked=load_validation_dataset(folder)
            daily=load_versioned_dataset(folder,'daily');features=load_versioned_dataset(folder,'features')
            contract=d06_dataset_contract(folder)
            source=cls(daily,namespace='production',dataset_contract=contract,features=features,evaluation=targets)
            source.verified_files=dict(checked);source.manifest=manifest
            return source
        except (ValueError,OSError,KeyError,TypeError) as exc:
            raise BacktestDataError('incompatible_dataset','Approved D06 data unavailable/incompatible: '+str(exc)) from exc

    @classmethod
    def synthetic_validation(cls,daily,*,dataset_contract=None):
        contract=dataset_contract or dict(namespace='synthetic',dataset_version='t03-synthetic')
        if contract.get('namespace')!='synthetic':
            raise BacktestDataError('incompatible_source','Synthetic fixtures cannot impersonate production data.')
        return cls(daily,namespace='synthetic',dataset_contract=contract)

    def instruments(self):
        return self._inventory.copy()

    def resolve(self,selection):
        inventory=self.instruments()
        if isinstance(selection,(tuple,list)) and len(selection)==3:selection=canonical_instrument(*selection)
        if not isinstance(selection,str):raise BacktestDataError('invalid_instrument','An exact instrument selection is required.')
        if selection in set(inventory.instrument_id):return selection
        matching=inventory.loc[inventory.symbol.eq(selection),'instrument_id']
        if len(matching)==1:return matching.iloc[0]
        if len(matching)>1:raise BacktestDataError('ambiguous_instrument','Symbol spans multiple warehouses/production years; select the exact instrument.')
        raise BacktestDataError('missing_instrument','No observations for the exact requested instrument; no substitution.')

    def observations(self,selection,start_date=None,end_date=None):
        key=self.resolve(selection)
        rows=self._rows.loc[self._rows.instrument_id.eq(key)]
        if start_date:rows=rows.loc[rows.trade_date.ge(pd.Timestamp(start_date))]
        if end_date:rows=rows.loc[rows.trade_date.le(pd.Timestamp(end_date))]
        return rows.copy().reset_index(drop=True)

    def replay_window(self,selection,start_date=None,end_date=None):
        rows=self.observations(selection,start_date,end_date)
        # The simulator's symbol parameter is a position key. Preserve the coffee
        # symbol explicitly while using canonical instrument_id for all holdings.
        rows['coffee_symbol']=rows['symbol'];rows['symbol']=rows['instrument_id']
        rows.attrs['t03_observation_contract']='exact-instrument-immediate-next-v1'
        rows.attrs['dataset_version']=self.dataset_version
        rows.attrs['namespace']=self.namespace
        rows.attrs['dataset_contract']=json.loads(json.dumps(self.dataset_contract))
        return rows

    def snapshot(self,observation_id,*,service=None,model_id=None):
        if observation_id not in self._locations:raise BacktestDataError('missing_observation','Exactly one known observation is required.')
        match=self._rows.iloc[[self._locations[observation_id]]]
        row=match.iloc[0];known=bool(pd.notna(row.closing_price_birr))
        price=float(row.closing_price_birr) if known else None
        feature_ready=bool(row.feature_eligible)
        reason=None if known else 'missing_current_price'
        eligibility={name:dict(eligible=known,reason=reason) for name in ['manual','history','buy_and_hold','persistence']}
        eligibility['history']=dict(eligible=True,reason=None if known else 'unknown_price_displayed_as_gap')
        for name,ready in [('sma',known and pd.notna(row.sma_7) and pd.notna(row.sma_21)),
                           ('rsi',known and pd.notna(row.strategy_rsi)),('ml',feature_ready),('fixed_blend',feature_ready)]:
            eligibility[name]=dict(eligible=bool(ready),reason=None if ready else (reason or 'insufficient_feature_history'))
        prediction=predict_at_observation(match,namespace=self.namespace,dataset_contract=self.dataset_contract,
            service=service,model_id=model_id)
        indicator={name:(float(value) if pd.notna(value) else None) for name,value in
            [('sma_7',row.sma_7),('sma_21',row.sma_21),('rsi',row.strategy_rsi)]}
        signals={name:dict(value) for name,value in eligibility.items()}
        for name in ['ml','fixed_blend']:
            available=prediction['status']=='available' and (name!='fixed_blend' or isinstance(service,FixedBlendService))
            signals[name]=dict(eligible=available,reason=None if available else prediction.get('code','missing_model'))
        return DecisionSnapshot(row.observation_id,row.instrument_id,row.trade_date.date().isoformat(),self.dataset_version,
            row.trade_date.date().isoformat(),CUTOFF,price,row.source_record_ids,feature_ready,
            eligibility,signals,indicator,{c:row[c] for c in MODEL_INPUT_COLUMNS},prediction)

    def persistence_forecast(self,observation_id):
        """Explicit price-only baseline, never a replacement for missing ML."""
        snap=self.snapshot(observation_id)
        if snap.current_price is None:return unavailable('missing_current_price','Persistence benchmark unavailable: current price is unknown.')
        return dict(status='available',model_id='explicit_persistence',label='Explicit next-observation unchanged-price benchmark',
            instrument_id=snap.instrument_id,observation_id=snap.observation_id,as_of=snap.as_of,
            pred_price=snap.current_price,pred_return=0.,confidence=None,prediction_interval=None)

    def execution_after(self,observation_id,instrument_id,*,end_date=None):
        key=self.resolve(instrument_id)
        index=self._locations.get(observation_id)
        if index is None or self._rows.iloc[index].instrument_id!=key:
            raise BacktestDataError('invalid_identity','Decision does not belong to the execution instrument/window.')
        if end_date and self._rows.iloc[index].trade_date>pd.Timestamp(end_date):
            raise BacktestDataError('invalid_identity','Decision occurs after the evaluation window.')
        successor=self._next.get(index)
        if successor is None or (end_date and self._rows.iloc[successor].trade_date>pd.Timestamp(end_date)):
            return dict(status='unavailable',code='no_observed_successor',reason='No immediate successor observed within the evaluation period.')
        row=self._rows.iloc[successor]
        result=dict(observation_id=row.observation_id,instrument_id=row.instrument_id,date=row.trade_date.date().isoformat(),
            price=None if pd.isna(row.closing_price_birr) else float(row.closing_price_birr),
            price_convention='next reported observation proxy; not verified executable ECX close')
        if result['price'] is None:return dict(result,status='unavailable',code='missing_execution_price',reason='Immediate successor price is unknown; no skipping/carry-forward.')
        return dict(result,status='available',code=None,reason=None)

    def validate_order(self,order):
        index=self._locations.get(order.decision_observation_id)
        if index is None:raise BacktestDataError('invalid_decision_context','Unknown frozen decision observation.')
        row=self._rows.iloc[index]
        if (row.instrument_id!=order.instrument_id or row.trade_date.date().isoformat()!=order.decision_date
                or pd.isna(row.closing_price_birr) or float(row.closing_price_birr)!=order.decision_price):
            raise BacktestDataError('invalid_decision_context','Frozen order does not match its exact observed decision context.')

    def evaluation_metadata(self,selection,start_date=None,end_date=None):
        if self._evaluation is None:return pd.DataFrame()
        key=self.resolve(selection)
        cols=['observation_id','instrument_id','trade_date','feature_target_eligible']+[c for c in self._evaluation if c.startswith('target_')]
        result=self._evaluation.loc[self._evaluation.instrument_id.eq(key),cols].copy()
        if start_date:result=result.loc[result.trade_date.ge(pd.Timestamp(start_date))]
        if end_date:result=result.loc[result.trade_date.le(pd.Timestamp(end_date))]
        result['evaluation_eligible']=result.target_available
        result['evaluation_exclusion_reason']=result.target_exclusion_reason
        if end_date:
            outside=result.target_observation_date.gt(pd.Timestamp(end_date))
            result.loc[outside,'evaluation_eligible']=False
            result.loc[outside,'evaluation_exclusion_reason']='outcome_outside_evaluation_period'
        return result

    def preparation(self,selection,start_date=None,end_date=None):
        rows=self.observations(selection,start_date,end_date);records=[]
        for r in rows.itertuples():
            snap=self.snapshot(r.observation_id)
            records.append(dict(observation_id=snap.observation_id,instrument_id=snap.instrument_id,
                dataset_version=snap.dataset_version,observation_date=snap.observation_date,as_of=snap.as_of,
                availability=snap.availability,current_price=snap.current_price,source_record_ids=snap.source_record_ids,
                feature_eligible=snap.feature_eligible,eligibility=snap.eligibility,signal_eligibility=snap.signal_eligibility,
                feature_inputs=snap.features,prediction_status=snap.prediction['status'],
                prediction_code=snap.prediction.get('code'),prediction_reason=snap.prediction.get('reason'),model_provenance=snap.prediction.get('provenance')))
        # This audit is intentionally separate from decision records and includes
        # future execution availability; it must never be supplied as predictors.
        opportunities=[dict(decision_observation_id=r.observation_id,**self.execution_after(r.observation_id,r.instrument_id,end_date=end_date)) for r in rows.itertuples()]
        return dict(decisions=records,execution_opportunities=opportunities,
            counts=dict(observations=len(rows),known_prices=int(rows.closing_price_birr.notna().sum()),
                ML_feature_ready=int(rows.feature_eligible.sum()),eligible={name:sum(x['eligibility'][name]['eligible'] for x in records) for name in ['manual','history','buy_and_hold','persistence','sma','rsi','ml','fixed_blend']},
                signal_eligible={name:sum(x['signal_eligibility'][name]['eligible'] for x in records) for name in ['manual','history','buy_and_hold','persistence','sma','rsi','ml','fixed_blend']},
                execution_available=sum(x['status']=='available' for x in opportunities)))


def require_source(value=None):
    if value is None:return BacktestSource.from_d06()
    if isinstance(value,BacktestSource):return value
    raise BacktestDataError('incompatible_source','Legacy/raw feature frames cannot bypass D06. Supply the approved source or an explicit synthetic-validation source.')


_REASON_TEXT={
    'insufficient_history_30':'fewer than 30 earlier price observations',
    'missing_current_price':'no price recorded for this day',
    'missing_price_in_prior_30':'a price is missing in the previous 30 observations',
    'insufficient_or_missing_market_history_30':'not enough market-wide history yet',
    'unavailable_required_feature':'a required input feature is not available yet',
}


def _plain_reasons(codes):
    """Readable version of feature-exclusion codes for on-screen messages."""
    parts=[c for c in str(codes).split(';') if c and c!='nan']
    return '; '.join(_REASON_TEXT.get(c,c.replace('_',' ')) for c in parts)+'.' if parts else 'features not ready.'


def predict_at_observation(frame,*,namespace,dataset_contract,service=None,model_id=None):
    """One causal observation through P02, with temporal/provenance binding."""
    row=frame.iloc[0];feature_ready=bool(row.feature_eligible)
    price=None if pd.isna(row.closing_price_birr) else float(row.closing_price_birr)
    prediction=unavailable('no_compatible_model',NO_MODEL_REASON)
    if not feature_ready:prediction=unavailable('ineligible_features','Forecast unavailable: '+_plain_reasons(row.exclusion_reasons))
    elif service is not None:
        if not isinstance(service,InferenceService) or service.namespace!=namespace:
            prediction=unavailable('untrusted_model','Forecast unavailable: service/data provenance namespaces differ.')
        elif model_id is None or model_id!=service.model_id:
            prediction=unavailable('incompatible_model','Forecast unavailable: choose an explicit model and immutable version.')
        else:
            components=list(service.components.values()) if isinstance(service,FixedBlendService) and isinstance(service.components,dict) else [service]
            incompatible=any(isinstance(s.dataset,dict) and s.dataset!=dataset_contract for s in components if hasattr(s,'dataset'))
            trained_later=False;invalid_training=False
            for s in components:
                loaded=getattr(s,'loaded',None)
                if loaded is None:continue # P02 returns its precise load/trust error.
                training=loaded.manifest.get('training',{})
                try:
                    cutoff=pd.Timestamp(training['cutoff']);last=pd.Timestamp(training['target_date_range'][1])
                    if pd.isna(cutoff) or pd.isna(last):raise ValueError('Unknown training period')
                    trained_later |= row.trade_date<cutoff or row.trade_date<=last
                except (ValueError,TypeError,KeyError):invalid_training=True
            if incompatible:prediction=unavailable('incompatible_model','Forecast unavailable: model and source dataset differ.')
            elif invalid_training:prediction=unavailable('invalid_training_provenance','Forecast unavailable: temporal training provenance is required.')
            elif trained_later:prediction=unavailable('model_not_yet_trained','Forecast unavailable: the decision precedes completion of the model training information period.')
            else:prediction=service.predict(request_from_observation(row,model_id),select_model_inputs(frame))
    if prediction['status']=='available':
        p=prediction.get('pred_price');r=prediction.get('pred_return')
        valid=lambda value:not isinstance(value,(bool,np.bool_)) and isinstance(value,(int,float,np.number)) and np.isfinite(value)
        if (not valid(p) or p<=0 or not valid(r) or r!=(p-price)/price):
            prediction=unavailable('invalid_model_output','Forecast unavailable: invalid price/return output; no fallback signal.')
        elif (prediction.get('instrument_id')!=row.instrument_id or prediction.get('observation_id')!=row.observation_id
                or str(prediction.get('as_of'))!=row.trade_date.date().isoformat()
                or prediction.get('model_id')!=model_id or not prediction.get('model_version')):
            prediction=unavailable('invalid_prediction_identity','Forecast unavailable: prediction identity/version is not the selected decision.')
    # P02's known target semantics are model metadata, but even null outcome
    # placeholders are omitted from the strategy decision interface.
    prediction={k:v for k,v in prediction.items() if k not in ('target_observation_date','target_price_t_plus_1','target_horizon_calendar_days')}
    return prediction


def _json_values(value):
    if isinstance(value,dict):return {k:_json_values(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_json_values(v) for v in value]
    if value is pd.NaT or value is pd.NA:return None
    if isinstance(value,(pd.Timestamp,np.datetime64)):return pd.Timestamp(value).isoformat()
    if isinstance(value,np.generic):return _json_values(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def export_preparation(source,selection,output_dir,*,start_date=None,end_date=None):
    """Fresh report directory only. Decision inputs/outcomes never share a table."""
    destination=Path(output_dir).resolve()
    if any(destination.is_relative_to(path.resolve()) for path in [PATHS.raw,PATHS.processed,PATHS.models]):
        raise ValueError('Preparation reports cannot overwrite protected data/model locations.')
    if destination.exists():raise FileExistsError('Preparation evidence is immutable; select a new report directory.')
    key=source.resolve(selection);prepared=source.preparation(key,start_date,end_date)
    evaluation=source.evaluation_metadata(key,start_date,end_date)
    destination.mkdir(parents=True,exist_ok=False)
    for name,value in dict(decision_inputs=prepared['decisions'],execution_opportunities=prepared['execution_opportunities'],
            evaluation_outcomes=evaluation.to_dict('records'),manifest=dict(schema_version='ecx.backtest-preparation.v1',
            dataset=source.dataset_contract,instrument_id=key,information_convention=CUTOFF,
            start_date=start_date,end_date=end_date,counts=prepared['counts'],model_input_allowlist=list(MODEL_INPUT_COLUMNS),
            limitations=['Observation-date after-close assumption; actual ECX publication/execution times unknown.',
                'Reported daily price proxy is not a verified executable close; T05 execution frictions remain.',
                'No ML serving default, candidate activation or real strategy performance evaluation.'])).items():
        (destination/(name+'.json')).write_text(json.dumps(_json_values(value),indent=2,allow_nan=False),encoding='utf-8')
    return destination


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=PATHS.approved_dataset)
    parser.add_argument('--instrument',required=True,help='Canonical instrument_id or an unambiguous symbol; never pool cohorts.')
    parser.add_argument('--start-date');parser.add_argument('--end-date')
    parser.add_argument('--output',type=Path,required=True,help='A new report directory; no dataset/model replacement.')
    args=parser.parse_args()
    export_preparation(BacktestSource.from_d06(args.dataset),args.instrument,args.output,start_date=args.start_date,end_date=args.end_date)
