"""Read-only warehouse forecasting API. Accepts feature-ready data, not raw transactions."""
from contextlib import asynccontextmanager
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
import os,json,re
import pandas as pd
from fastapi import FastAPI,HTTPException,Query
from pydantic import BaseModel, Field
from typing import Any

class ForecastRequest(BaseModel):
    records: list[dict[str,Any]] = Field(min_length=1,max_length=1000)

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def as_records(frame):
    return json.loads(frame.to_json(orient='records',date_format='iso'))

def create_app(root=None):
    project=Path(root or os.environ.get('PROJECT_ROOT','/project')).resolve()
    reports=project/'reports'/'stage6'
    forecast_file=project/'predictions'/'stage6'/'batch_forecasts.parquet'
    @asynccontextmanager
    async def lifespan(app):
        cfg=read_json(project/'config'/'stage6_config.json')
        release=(project/cfg['release_path']).resolve()
        if not release.is_relative_to(project/'models'/'stage6'/'registry'):
            raise RuntimeError('Invalid release path')
        code=release/'warehouse_pipeline.py'
        if not code.is_file():
            raise RuntimeError('Run Stage 6.3 with the versioned pipeline first')
        import hashlib
        m=read_json(release/'manifest.json')
        if hashlib.sha256(code.read_bytes()).hexdigest()!=m['source_hashes']['pipeline']:
            raise RuntimeError('Pipeline source hash mismatch')
        spec=spec_from_file_location('warehouse_release_pipeline',code)
        pipeline=module_from_spec(spec); spec.loader.exec_module(pipeline)
        manifest,models=pipeline.load_release(release)
        if manifest['version']!=cfg['release_id']:
            raise RuntimeError('Config and manifest version mismatch')
        if not forecast_file.exists(): raise RuntimeError('Stage 6 batch forecasts missing')
        index=pd.read_parquet(forecast_file,columns=['product_id','origin_date'])
        index['origin_date']=pd.to_datetime(index.origin_date).dt.strftime('%Y-%m-%d')
        app.state.cfg=cfg;app.state.manifest=manifest
        app.state.models=models;app.state.pipeline=pipeline
        app.state.catalog=index.drop_duplicates()
        yield

    app=FastAPI(title='Warehouse Demand Forecasting API',version='1.0.0',lifespan=lifespan,
                description='Frozen CatBoost point and quantile inference, historical forecast replay and monitoring. No inventory orders are placed.')

    @app.get('/health')
    def health():
        return {'status':'ready','release_id':app.state.manifest['version']}

    @app.get('/model')
    def model():
        m=app.state.manifest
        return {k:m[k] for k in ['version','model_name','experiment','features','categorical_features','forecast_horizon','quantiles','source_mlflow_run_id']}

    @app.get('/catalog')
    def catalog(product_id:str|None=None):
        idx=app.state.catalog
        if product_id is None:
            return {'products':sorted(idx.product_id.astype(str).unique().tolist())}
        dates=idx.loc[idx.product_id.astype(str).eq(product_id),'origin_date'].unique().tolist()
        if not dates:raise HTTPException(404,'Unknown product')
        return {'product_id':product_id,'origin_dates':sorted(dates)}

    @app.get('/forecasts')
    def forecasts(product_id:str,origin_date:str):
        if not re.fullmatch(r'\d{4}-\d{2}-\d{2}',origin_date):
            raise HTTPException(422,'origin_date must be YYYY-MM-DD')
        try: date=pd.Timestamp(origin_date)
        except ValueError:raise HTTPException(422,'Invalid origin_date')
        frame=pd.read_parquet(forecast_file,filters=[('product_id','=',product_id),('origin_date','=',date)])
        if frame.empty:raise HTTPException(404,'No stored forecast for product and origin')
        frame=frame.sort_values('forecast_horizon')
        return {'source':'historical_test_replay','release_id':app.state.manifest['version'],'records':as_records(frame)}

    @app.post('/predict')
    def predict(request:ForecastRequest):
        df=pd.DataFrame(request.records)
        try:
            out,quality,stats=app.state.pipeline.predict_batch(df,app.state.manifest,app.state.models)
        except (ValueError,TypeError,KeyError) as e:
            raise HTTPException(422,str(e)) from e
        return {'stats':stats,'records':as_records(out),'quality':as_records(quality)}

    @app.get('/monitoring')
    def monitoring():
        decision=read_json(reports/'monitoring_decision.json')
        performance=as_records(pd.read_csv(reports/'performance_monitoring.csv'))
        drift=as_records(pd.read_csv(reports/'feature_drift.csv'))
        return {'decision':decision,'performance':performance,'feature_drift':drift}
    return app

app=create_app()
