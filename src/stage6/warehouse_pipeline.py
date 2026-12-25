"""Stage 6: versioned CatBoost inference and monitoring for engineered inputs."""
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

KEY = ['product_id', 'origin_date', 'forecast_horizon']
ROLES = ['daily', 'cumulative']
TARGETS = {'daily': 'target_daily_demand', 'cumulative': 'target_cumulative_demand'}
Q = [10, 50, 90]

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')

def load_release(release):
    release = Path(release)
    manifest = json.loads((release/'manifest.json').read_text())
    models = {}
    for name, artifact in manifest['artifacts'].items():
        path = release/artifact['file']
        if sha256(path) != artifact['sha256']:
            raise ValueError(f'Failed integrity check: {path}')
        m = CatBoostRegressor()
        m.load_model(str(path))
        assert list(m.feature_names_) == manifest['features'], name
        assert [manifest['features'][i] for i in m.get_cat_feature_indices()] == manifest['categorical_features'], name
        models[name] = m
    return manifest, models

def validate_input(df, manifest):
    features = manifest['features']
    required = set(KEY + ['target_date'] + features)
    missing = sorted(required-set(df.columns))
    if missing:
        raise ValueError(f'Missing columns: {missing}')
    if df.empty:
        raise ValueError('Empty batch')
    df = df.copy()
    for c in ['origin_date','target_date']:
        df[c] = pd.to_datetime(df[c], errors='raise').dt.normalize()
    if df[KEY+['target_date']].isna().any().any():
        raise ValueError('Null forecast keys or dates')
    if df.duplicated(KEY).any():
        raise ValueError('Duplicate forecast keys')
    h = pd.to_numeric(df.forecast_horizon, errors='raise')
    if not (h.between(1,manifest['forecast_horizon']) & (h % 1 == 0)).all():
        raise ValueError('Invalid horizon')
    if not df.target_date.eq(df.origin_date+pd.to_timedelta(h-1, unit='D')).all():
        raise ValueError('Invalid target date')
    df['forecast_horizon'] = h
    quality = []
    cats = set(manifest['categorical_features'])
    for col in features:
        s = df[col]
        invalid = 0
        if col not in cats:
            n = pd.to_numeric(s, errors='coerce')
            invalid = int((s.notna() & (n.isna() | np.isinf(n))).sum())
            if invalid:
                raise ValueError(f'{col}: {invalid} invalid numeric values')
        quality.append({'feature':col,'missing_pct':float(s.isna().mean()*100),
                        'invalid_numeric':invalid,'dtype':str(s.dtype)})
    return df, pd.DataFrame(quality)

def make_pool(df, model):
    cols = list(model.feature_names_)
    cat_idx = model.get_cat_feature_indices()
    X = df[cols].copy()
    cat_cols = {cols[i] for i in cat_idx}
    for c in cols:
        if c in cat_cols:
            X[c] = X[c].astype('string').fillna('missing').astype(str)
        else:
            X[c] = pd.to_numeric(X[c], errors='coerce')
    return Pool(X, cat_features=cat_idx)

def predict_batch(df, manifest, models):
    df, quality = validate_input(df, manifest)
    out = df[KEY+['target_date']].copy()
    if 'category' in df.columns:
        out['category'] = df['category']
    started = time.perf_counter()
    for role in ROLES:
        p = models[role+'_point']
        q = models[role+'_quantile']
        point = np.asarray(p.predict(make_pool(df,p))).reshape(-1)
        raw = np.asarray(q.predict(make_pool(df,q)))
        if raw.shape != (len(df),3) or not np.isfinite(raw).all() or not np.isfinite(point).all():
            raise ValueError(f'Invalid {role} predictions')
        out[role+'_point'] = np.maximum(point,0)
        out[role+'_raw_crossing'] = (np.diff(raw,axis=1)<0).any(axis=1)
        corrected = np.sort(np.maximum(raw,0),axis=1)
        for i, qlevel in enumerate(Q):
            out[f'{role}_p{qlevel}'] = corrected[:,i]
    elapsed = time.perf_counter()-started
    return out, quality, {'rows':len(out),'inference_seconds':elapsed,
                          'rows_per_second':len(out)/max(elapsed,1e-9),'version':manifest['version']}

def _distribution(ref, current, categorical):
    # Learn bins/categories from reference only; reserve a separate missing bucket.
    if categorical:
        a = ref.astype('string').fillna('__MISSING__')
        b = current.astype('string').fillna('__MISSING__')
        top = set(a[a.ne('__MISSING__')].value_counts().head(25).index)
        def bucket(s):
            return s.where(s.isin(top|{'__MISSING__'}),'__OTHER__')
        levels = sorted(top|{'__MISSING__','__OTHER__'})
        return (bucket(a).value_counts().reindex(levels,fill_value=0).to_numpy(float),
                bucket(b).value_counts().reindex(levels,fill_value=0).to_numpy(float))
    a = pd.to_numeric(ref,errors='coerce').to_numpy(dtype=float,na_value=np.nan)
    b = pd.to_numeric(current,errors='coerce').to_numpy(dtype=float,na_value=np.nan)
    af = a[np.isfinite(a)]
    if len(af)==0:
        return np.array([0,len(a)],float), np.array([np.isfinite(b).sum(),(~np.isfinite(b)).sum()],float)
    unique = np.unique(af)
    if len(unique)==1:
        # Separate constant reference value from either side.
        v=unique[0]
        def counts(x):
            return np.array([(x<v).sum(),(x==v).sum(),(x>v).sum(),(~np.isfinite(x)).sum()],float)
        return counts(a),counts(b)
    cuts = np.unique(np.quantile(af,np.linspace(0,1,11)[1:-1]))
    bins = np.r_[-np.inf,cuts,np.inf]
    def counts(x):
        valid=np.isfinite(x)
        return np.r_[np.histogram(x[valid],bins=bins)[0],(~valid).sum()].astype(float)
    return counts(a),counts(b)

def drift_report(reference,current,manifest,warning=0.10,critical=0.25):
    rows=[]
    cats=set(manifest['categorical_features'])
    for col in manifest['features']:
        a,b=_distribution(reference[col],current[col],col in cats)
        # Add a small pseudocount, avoiding division by zero.
        p=(a+0.5)/(a.sum()+0.5*len(a))
        q=(b+0.5)/(b.sum()+0.5*len(b))
        psi=float(np.sum((q-p)*np.log(q/p)))
        rows.append({'feature':col,'PSI':psi,
                     'reference_missing_pct':float(reference[col].isna().mean()*100),
                     'current_missing_pct':float(current[col].isna().mean()*100),
                     'status':'critical' if psi>=critical else 'warning' if psi>=warning else 'ok'})
    return pd.DataFrame(rows).sort_values('PSI',ascending=False)

def evaluate_labeled(batch, predictions):
    joined=predictions.merge(batch[KEY+list(TARGETS.values())],on=KEY,validate='one_to_one')
    rows=[]
    for role,target in TARGETS.items():
        y=joined[target].to_numpy(dtype=float,na_value=np.nan)
        p=joined[role+'_point'].to_numpy(float)
        lo=joined[role+'_p10'].to_numpy(float)
        hi=joined[role+'_p90'].to_numpy(float)
        mask=np.isfinite(y)&np.isfinite(p)&np.isfinite(lo)&np.isfinite(hi)
        if not mask.any():
            raise ValueError(f'{role}: no usable labels')
        y,p,lo,hi=y[mask],p[mask],lo[mask],hi[mask]
        den=np.abs(y).sum()
        rows.append({'target':role,'n':int(mask.sum()),'MAE':float(np.abs(y-p).mean()),
                     'WAPE':float(100*np.abs(y-p).sum()/den) if den>0 else None,
                     'bias':float((p-y).mean()),'PICP_pct':float(100*((y>=lo)&(y<=hi)).mean())})
    return pd.DataFrame(rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release',required=True)
    parser.add_argument('--input',required=True,help='Stage 3 style feature-ready Parquet')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    manifest,models=load_release(args.release)
    out,quality,stats=predict_batch(pd.read_parquet(args.input),manifest,models)
    target=Path(args.output)
    target.parent.mkdir(parents=True,exist_ok=True)
    out.to_parquet(target,index=False)
    quality.to_csv(target.with_suffix('.quality.csv'),index=False)
    write_json(target.with_suffix('.run.json'),stats)
    print(json.dumps(stats,indent=2))

if __name__=='__main__':
    main()
