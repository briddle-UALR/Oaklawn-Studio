"""Prediction routing for baseline/TabNet history models and legacy TabNet models.

The prediction output is a within-race relative score, NOT calibrated win odds.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from features import make_features,validate_card
from results_store import load_results

ROOT = Path(__file__).resolve().parent          # models/: code, trained models and model_meta.json
PROJECT_ROOT=ROOT.parent
PROJECT_META_PATH=ROOT/'model_meta.json'

class ModelNotReady(RuntimeError):pass


def current_meta_path():
    return PROJECT_META_PATH


def resolve_model_path(filename:str):
    path=Path(filename)
    if path.is_absolute():return path
    options=[PROJECT_ROOT/path, ROOT/path]
    return next((p for p in options if p.is_file()),options[0])


def model_status():
    meta_path=current_meta_path()
    if not meta_path.is_file():return False,'No active trained model yet. Use the Model Training tab once you have enough history.'
    try:
        meta=json.loads(meta_path.read_text(encoding='utf-8'))
        path=resolve_model_path(meta['model_path'])
        if not path.is_file():return False,f'Model artifact missing: {path}'
        if meta.get('feature_schema')=='history_v1':
            if meta.get('model_type')=='tabnet':
                try:from pytorch_tabnet.tab_model import TabNetClassifier
                except ImportError:return False,'Install optional TabNet dependencies first (see Model Training).'
            elif meta.get('model_type')=='baseline':
                try:import sklearn,joblib
                except ImportError:return False,'Install the project requirements (requirements.txt) for the baseline model.'
            else:return False,'Unsupported model type in metadata.'
            return True,f"Active {meta['model_type']} model: {meta.get('version','unknown')}"
        from pytorch_tabnet.tab_model import TabNetClassifier
        if not meta.get('feature_columns'):return False,'No legacy model feature list.'
        return True,'Legacy TabNet model detected. Verify original feature contract.'
    except (ValueError,KeyError,TypeError,OSError,ImportError) as exc:
        return False,f'Model configuration not ready: {exc}'


def predict_race(card:pd.DataFrame):
    ready,reason=model_status()
    if not ready:raise ModelNotReady(reason)
    meta=json.loads(current_meta_path().read_text(encoding='utf-8'))
    if meta.get('feature_schema')=='history_v1':
        from model_lab import model_scores
        return model_scores(card,load_results(),meta)
    problems=validate_card(card,meta['feature_columns'])
    if problems:raise ValueError(' '.join(problems))
    from pytorch_tabnet.tab_model import TabNetClassifier
    model=TabNetClassifier()
    model.load_model(str(resolve_model_path(meta['model_path'])))
    matrix=make_features(card)[meta['feature_columns']].to_numpy(dtype=np.float32)
    probabilities=model.predict_proba(matrix)
    index=int(meta.get('positive_class_index',1))
    if probabilities.ndim!=2 or not 0<=index<probabilities.shape[1]:
        raise ValueError('Legacy model did not provide the configured positive class.')
    scores=probabilities[:,index]
    if not np.isfinite(scores).all() or scores.sum()<=0:
        raise ValueError('Invalid model scores.')
    out=card.copy().reset_index(drop=True)
    out['model_win_score']=scores
    out['relative_share_pct']=scores/scores.sum()*100
    return out.sort_values('relative_share_pct',ascending=False).reset_index(drop=True)
