"""Train time-separated baseline/TabNet models from pre-race features.

Model artifacts are only loaded from this local project's models/ folder.
No results chart post-race signals enter the feature vectors.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import json
import shutil
import re

import joblib
import numpy as np
import pandas as pd
from history_features import MODEL_FEATURES, build_training_frame, features_for_card, group_races

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / 'models'
META_PATH = MODEL_DIR / 'model_meta.json'


class InsufficientHistory(ValueError):
    pass


def _safe_arr(df:pd.DataFrame):
    return df[MODEL_FEATURES].replace([np.inf,-np.inf],np.nan).astype(float)


def chronological_split(data: pd.DataFrame, test_fraction: float = .22):
    """Split at a whole DATE boundary so a day's results cannot leak."""
    days=sorted(data['race_date'].unique())
    if len(days) < 12:
        raise InsufficientHistory('Need results spanning at least 12 separate racing dates before training.')
    cut = days[min(len(days)-1, max(1, int(len(days)*(1-test_fraction))))]
    train=data[data['race_date'] < cut].copy()
    test=data[data['race_date'] >= cut].copy()
    if train.empty or test.empty:
        raise InsufficientHistory('Could not create a date-separated holdout set.')
    return train,test,cut


def prepare_data(history: pd.DataFrame, *, minimum_races: int = 80, minimum_horses: int = 400):
    if len(history) < minimum_horses:
        raise InsufficientHistory(f'Need at least {minimum_horses} historical horse-result rows; currently {len(history)}.')
    racecount=history[['race_date','track','race_number']].drop_duplicates().shape[0]
    if racecount < minimum_races:
        raise InsufficientHistory(f'Need at least {minimum_races} completed races; currently {racecount}.')
    if history[['race_date','track','race_number','horse','finish_position']].isna().any().any():
        raise ValueError('Resolve missing race IDs, horses, and finishes before training.')
    data=build_training_frame(history)
    # Require a known winner and 2+ starters; incomplete result charts cannot define a race.
    kept=[]
    for _,race in group_races(data):
        if len(race)>=2 and int(race['won'].sum())==1:
            kept.append(race)
    if not kept: raise InsufficientHistory('No complete races with one winner and at least two starters.')
    data=pd.concat(kept,ignore_index=True)
    return chronological_split(data)


def shares_from_scores(df: pd.DataFrame, scores: np.ndarray):
    df=df.copy().reset_index(drop=True)
    df['score']=np.clip(np.asarray(scores,dtype=float),1e-10,None)
    df['share']=df['score']/df.groupby(['race_date','track','race_number'])['score'].transform('sum')
    return df


def evaluate(df:pd.DataFrame, raw_scores:np.ndarray):
    result=shares_from_scores(df, raw_scores)
    per_race=[]
    for key, race in group_races(result):
        if len(race)<2 or race['won'].sum()!=1: continue
        winner=race.loc[race['won']==1].iloc[0]
        guess=race.iloc[int(np.argmax(race['share'].to_numpy()))]
        p=race['share'].to_numpy(float)
        y=race['won'].to_numpy(float)
        uniform=np.full(len(race),1/len(race))
        per_race.append(dict(race_date=key[0], track=key[1], race_number=int(key[2]),
            field_size=len(race), actual_winner=str(winner['horse']),
            selected_horse=str(guess['horse']), top_pick_correct=int(guess['won']),
            winner_share=float(winner['share']),
            log_loss=float(-np.log(max(float(winner['share']),1e-10))),
            brier=float(np.sum((p-y)**2)),
            uniform_log_loss=float(-np.log(1/len(race))),
            uniform_brier=float(np.sum((uniform-y)**2))))
    if not per_race: raise ValueError('No evaluable holdout races.')
    detail=pd.DataFrame(per_race)
    summary={
        'holdout_races': int(len(detail)),
        'top_pick_accuracy':float(detail['top_pick_correct'].mean()),
        'race_log_loss':float(detail['log_loss'].mean()),
        'race_brier_score':float(detail['brier'].mean()),
        'uniform_log_loss':float(detail['uniform_log_loss'].mean()),
        'uniform_brier_score':float(detail['uniform_brier'].mean()),
    }
    return summary,detail,result


def train(dataset,kind='baseline',*,max_epochs=30):
    """Train on earlier dates, test on later dates, save an INACTIVE model candidate.

    `dataset` is the path of the dataset file. Training is authorized HERE, by
    training_gate.authorize (the fail-closed quality gate), so no caller can skip it, and the model
    is fitted only on the rows that check evaluated. There is no approval argument and no bypass.
    A model becomes active only via activate_candidate().
    """
    if kind not in ('baseline','tabnet'):raise ValueError('Unknown model type.')
    import training_gate
    if isinstance(dataset,pd.DataFrame):
        raise training_gate.TrainingNotAuthorized('model_lab.train needs the dataset FILE so its approval can be '
                                                  'verified; an in-memory DataFrame cannot be authorized.')
    authorization=training_gate.authorize(dataset)
    history=authorization.rows
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    train_rows,test_rows,cut=prepare_data(history)
    if train_rows['won'].nunique()<2:raise InsufficientHistory('Training set lacks both winners and nonwinners.')
    x_train=_safe_arr(train_rows)
    x_test=_safe_arr(test_rows)
    y_train=train_rows['won'].to_numpy(dtype=int)
    y_test=test_rows['won'].to_numpy(dtype=int)
    timestamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    version=f'{kind}_{timestamp}'
    MODEL_DIR.mkdir(parents=True,exist_ok=True)
    if kind=='baseline':
        model=Pipeline([
            ('imputer',SimpleImputer(strategy='median',keep_empty_features=True)),
            ('scaler',StandardScaler()),
            ('classifier',LogisticRegression(max_iter=1000))
        ])
        model.fit(x_train,y_train)
        predicted=model.predict_proba(x_test)[:,1]
        coefficients=model.named_steps['classifier'].coef_[0]
        weights=dict(zip(MODEL_FEATURES,[round(float(v),5) for v in coefficients]))
        path=MODEL_DIR / f'{version}.joblib'
        joblib.dump(model,path)
        model_relpath=str(path.relative_to(ROOT)).replace('\\','/')
        preprocessing='scikit-learn fitted median imputation + standard scaler'
    else:
        try:
            from pytorch_tabnet.tab_model import TabNetClassifier
        except ImportError as exc:
            raise ImportError('Install optional TabNet dependencies first: py -3.11 -m pip install pytorch-tabnet') from exc
        imputer=SimpleImputer(strategy='median',keep_empty_features=True).fit(x_train)
        tr=imputer.transform(x_train).astype(np.float32)
        te=imputer.transform(x_test).astype(np.float32)
        model=TabNetClassifier(seed=42,verbose=0,n_d=8,n_a=8,n_steps=3)
        model.fit(X_train=tr,y_train=y_train,eval_set=[(te,y_test)],
                  eval_metric=['auc'],max_epochs=int(max_epochs),patience=8,
                  batch_size=min(512,max(64,len(tr)//4)),virtual_batch_size=32)
        predicted=model.predict_proba(te)[:,1]
        weights=dict(zip(MODEL_FEATURES,[round(float(v),5) for v in model.feature_importances_]))
        saved=model.save_model(str(MODEL_DIR / version))
        path=Path(saved)
        model_relpath=str(path.relative_to(ROOT)).replace('\\','/')
        preprocessing='Fitted median imputation from earlier-date training split'
    summary,details,scored=evaluate(test_rows,predicted)
    metadata={
        'model_type':kind,'version':version,'model_path':model_relpath,
        'feature_schema':'history_v1','feature_columns':MODEL_FEATURES,
        'train_end_exclusive':str(cut),'holdout_start':str(cut),
        'train_races':int(train_rows[['race_date','track','race_number']].drop_duplicates().shape[0]),
        'train_horses':len(train_rows), 'test_horses':len(test_rows),
        'trained_at':datetime.now().isoformat(timespec='seconds'),
        'metrics':summary,'feature_importance':weights,
        'impute_values':([float(x) for x in imputer.statistics_] if kind=='tabnet' else None),
        'preprocessing':preprocessing,
        'training_authorization':authorization.record(),
        'caution':'Normalized scores are not calibrated future win probabilities.'
    }
    (MODEL_DIR/f'{version}.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    details.to_csv(MODEL_DIR / f'{version}_holdout.csv',index=False)
    scored.to_csv(MODEL_DIR / f'{version}_holdout_horses.csv',index=False)
    return metadata,details


def candidates():
    if not MODEL_DIR.exists():return []
    all_meta=[]
    for path in sorted(MODEL_DIR.glob('*.json')):
        if path.name=='model_meta.json':continue
        try:
            meta=json.loads(path.read_text(encoding='utf-8'))
            if meta.get('feature_schema')=='history_v1' and (ROOT/meta['model_path']).is_file():
                all_meta.append(meta)
        except (ValueError,KeyError,TypeError):continue
    return sorted(all_meta,key=lambda x:x['version'],reverse=True)


def active_meta():
    if not META_PATH.exists():return None
    try:return json.loads(META_PATH.read_text(encoding='utf-8'))
    except (ValueError,OSError):return None


def activate_candidate(version:str):
    available={m['version']:m for m in candidates()}
    if version not in available: raise ValueError('Model version missing or not available.')
    MODEL_DIR.mkdir(exist_ok=True)
    if META_PATH.exists():
        archive=MODEL_DIR/'previous_active.json'
        shutil.copy2(META_PATH,archive)
    META_PATH.write_text(json.dumps(available[version],indent=2),encoding='utf-8')
    return available[version]


def model_scores(card:pd.DataFrame,history:pd.DataFrame,meta:dict):
    # Essential current-card fields must be genuinely present; prior-history
    # fields may be missing and are handled by the saved training imputer.
    if len(card)<2:
        raise ValueError('Enter at least two horses in the race to score.')
    must_have=['race_date','track','race_number','horse','surface','post_position','distance_furlongs']
    missing=[k for k in must_have if k not in card.columns]
    if missing:
        raise ValueError('Current racing form is missing: '+', '.join(missing))
    if card['horse'].astype(str).map(lambda x:x.strip().casefold()).duplicated().any():
        raise ValueError('The same horse appears more than once in the selected race.')
    if pd.to_numeric(card['post_position'],errors='coerce').isna().any():
        raise ValueError('Every runner needs a valid post position.')
    if pd.to_numeric(card['distance_furlongs'],errors='coerce').isna().any():
        raise ValueError('Every runner needs a valid race distance in furlongs.')
    if not card['surface'].astype(str).str.title().isin(['Dirt','Turf','Synthetic']).all():
        raise ValueError('Set each runner surface to Dirt, Turf or Synthetic.')
    if card[['race_date','track','race_number']].drop_duplicates().shape[0]!=1:
        raise ValueError('Score one race at a time; select the race in the dashboard.')
    if meta.get('feature_schema')!='history_v1':
        raise ValueError('This model is not a history_v1 model.')
    f=features_for_card(card,history)
    x=_safe_arr(f)
    path=(ROOT/meta['model_path']).resolve()
    if MODEL_DIR.resolve() not in path.parents or not path.is_file():
        raise ValueError('Model artifact is missing from this project models folder.')
    if meta['model_type']=='baseline':
        model=joblib.load(path)  # Only models created by this app on the local machine.
        scores=model.predict_proba(x)[:,1]
    elif meta['model_type']=='tabnet':
        from pytorch_tabnet.tab_model import TabNetClassifier
        values=np.asarray(meta['impute_values'],dtype=float)
        matrix=x.to_numpy(dtype=float)
        if len(values)!=matrix.shape[1]: raise ValueError('Saved imputer feature count mismatch.')
        matrix=np.where(np.isfinite(matrix),matrix,values).astype(np.float32)
        model=TabNetClassifier()
        model.load_model(str(path))
        scores=model.predict_proba(matrix)[:,1]
    else:raise ValueError('Unsupported model type.')
    if not np.isfinite(scores).all() or (scores<0).any() or scores.sum()<=0:
        raise ValueError('Model returned invalid scores.')
    out=card.copy().reset_index(drop=True)
    out['model_win_score']=scores
    out['relative_share_pct']=scores/scores.sum()*100
    return out.sort_values('relative_share_pct',ascending=False).reset_index(drop=True)


def to_decimal_odds(value):
    """Return net odds-to-one from a quoted American horse-racing odds fraction."""
    if value is None or pd.isna(value):return np.nan
    s=str(value).strip().replace(' ','')
    try:
        if '-' in s or '/' in s:
            a,b=re.split(r'[-/]',s,maxsplit=1)
            return float(a)/float(b) if float(b)>0 else np.nan
        val=float(s)
        return val if val>=0 else np.nan
    except (ValueError,ZeroDivisionError):return np.nan


def odds_comparison(predictions:pd.DataFrame):
    out=predictions.copy()
    out['odds_to_one']=out['morning_line'].map(to_decimal_odds)
    out['market_implied_pct']=100/(out['odds_to_one']+1)
    out.loc[~np.isfinite(out['odds_to_one']),'market_implied_pct']=np.nan
    out['model_share_minus_implied_pp']=out['relative_share_pct']-out['market_implied_pct']
    return out[['horse','morning_line','relative_share_pct','market_implied_pct','model_share_minus_implied_pp']]
