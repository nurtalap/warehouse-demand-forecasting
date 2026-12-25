"""Initial read-only forecasting and monitoring dashboard; Stage 7 adds optimization."""
import os
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title='Warehouse Demand Forecasting',layout='wide')
API=os.environ.get('API_URL','http://localhost:8000')
def get(path,params=None):
    response=requests.get(API+path,params=params,timeout=30)
    response.raise_for_status()
    return response.json()

st.title('Warehouse demand forecasting')
try:
    health=get('/health')
    model=get('/model')
    mon=get('/monitoring')
    products=get('/catalog')['products']
except (requests.RequestException,ValueError,KeyError) as e:
    st.error(f'API is unavailable: {e}')
    st.stop()
st.caption(f"Model: {model['model_name']} · Version: {health['release_id']} · Synthetic data, historical replay")
forecast_tab,monitor_tab=st.tabs(['Demand forecasts','Monitoring'])
with forecast_tab:
    left,right=st.columns(2)
    product=left.selectbox('Product',products)
    dates=get('/catalog',{'product_id':product})['origin_dates']
    origin=right.selectbox('Forecast origin',dates,index=len(dates)-1)
    try:
        rows=get('/forecasts',{'product_id':product,'origin_date':origin})['records']
    except requests.RequestException as e:
        st.warning(str(e))
        st.stop()
    df=pd.DataFrame(rows).sort_values('forecast_horizon')
    for role,label in [('daily','Daily demand'),('cumulative','Cumulative demand')]:
        st.subheader(label)
        chart=df.set_index('forecast_horizon')[[f'{role}_{q}' for q in ['point','p10','p50','p90']]]
        chart.columns=['Point','P10','P50','P90']
        st.line_chart(chart)
    st.dataframe(df,use_container_width=True,hide_index=True)
    st.info('Stored holdout forecasts only; replenishment optimization and policy simulation are added in Stage 7.')
with monitor_tab:
    decision=mon['decision']
    st.subheader('Monitoring gate: '+decision['status'])
    perf=pd.DataFrame(mon['performance'])
    cols=st.columns(len(perf))
    for col,record in zip(cols,perf.to_dict('records')):
        col.metric(f"{record['target'].title()} WAPE",f"{record['WAPE']:.2f}%")
        col.metric(f"{record['target'].title()} interval coverage",f"{record['PICP_pct']:.2f}%")
    st.dataframe(perf,use_container_width=True,hide_index=True)
    drift=pd.DataFrame(mon['feature_drift']).sort_values('PSI',ascending=False)
    st.subheader('Feature drift')
    st.bar_chart(drift.head(15).set_index('feature')['PSI'])
    st.dataframe(drift,use_container_width=True,hide_index=True)
    st.json(decision['alerts'])
