"""Reproduce the bootcamp's Day 3 probability model and held-out evaluation."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ['x','y','under_pressure','first_time','one_on_one','defenders_in_way','distance','angle']
CAT = ['body_part','shot_type','technique','play_pattern']

def add_features(data):
    d = data.copy()
    d['distance'] = np.sqrt((120-d.x)**2 + (40-d.y)**2)
    d['angle'] = np.degrees(np.abs(np.arctan2(44-d.y,120-d.x)-np.arctan2(36-d.y,120-d.x)))
    return d

def new_model():
    prep = ColumnTransformer([
        ('num', Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]), NUM),
        ('cat', Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]), CAT),
    ])
    # C=10 is the value selected by the notebook's GridSearchCV.
    # No class weighting, as in its separate probability model.
    return Pipeline([('prep',prep),('clf',LogisticRegression(max_iter=1000,C=10))])

def train(data):
    d=add_features(data)
    X,y=d[NUM+CAT],d.is_goal
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    evaluation_model=new_model().fit(X_train,y_train)
    test=d.loc[X_test.index].copy()
    test['our_xg']=evaluation_model.predict_proba(X_test)[:,1]
    scores={}
    for label,col in [('Our model','our_xg'),('StatsBomb','statsbomb_xg')]:
        p=test[col]
        scores[label]={'ROC AUC':roc_auc_score(y_test,p),'Brier score':brier_score_loss(y_test,p),'Log loss':log_loss(y_test,p),'Total xG':p.sum()}
    # Separate full-data model for new predictions, as in Day 3.
    model=new_model().fit(X,y)
    return model,test,pd.DataFrame(scores).T

def predict(model,shot):
    return float(model.predict_proba(add_features(pd.DataFrame([shot]))[NUM+CAT])[0,1])

def explain(model, shot, reference_data):
    """Exact additive log-odds differences from mean training features.

    This is a linear-model explanation, not a causal effect or probability delta.
    Group one-hot categories under their original input names.
    """
    prep = model.named_steps['prep']
    coef = model.named_steps['clf'].coef_[0]
    ref = prep.transform(add_features(reference_data)[NUM+CAT])
    mean = np.asarray(ref.mean(axis=0)).ravel()
    point = prep.transform(add_features(pd.DataFrame([shot]))[NUM+CAT])
    point = np.asarray(point.toarray() if hasattr(point, 'toarray') else point).ravel()
    delta = (point-mean)*coef
    values = dict(zip(NUM,delta[:len(NUM)]))
    encoder = prep.named_transformers_['cat'].named_steps['onehot']
    offset = len(NUM)
    for col,categories in zip(CAT,encoder.categories_):
        values[col] = float(delta[offset:offset+len(categories)].sum())
        offset += len(categories)
    baseline = float(model.named_steps['clf'].intercept_[0] + mean @ coef)
    return baseline, pd.Series(values,dtype=float)
