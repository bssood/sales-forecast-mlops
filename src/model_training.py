import os, json
from pathlib import Path
import joblib, numpy as np, pandas as pd
from huggingface_hub import hf_hub_download, HfApi
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import RandomizedSearchCV, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
TARGET='Product_Store_Sales_Total'
def main():
    repo=os.environ['HF_DATASET_REPO'];token=os.environ['HF_TOKEN']
    train=pd.read_csv(hf_hub_download(repo_id=repo,repo_type='dataset',filename='processed/train.csv',token=token))
    test=pd.read_csv(hf_hub_download(repo_id=repo,repo_type='dataset',filename='processed/test.csv',token=token))
    X=train.drop(columns=[TARGET]);y=train[TARGET]
    Xt=test.drop(columns=[TARGET]);yt=test[TARGET]
    prep=ColumnTransformer([
        ('num',SimpleImputer(strategy='median'),make_column_selector(dtype_include=np.number)),
        ('cat',Pipeline([('fill',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),make_column_selector(dtype_exclude=np.number))])
    choices={
      'decision_tree':(DecisionTreeRegressor(random_state=42),{'model__max_depth':[4,8,12,None],'model__min_samples_leaf':[1,3,8]}),
      'random_forest':(RandomForestRegressor(random_state=42,n_jobs=1),{'model__n_estimators':[100,200],'model__max_depth':[8,16,None],'model__min_samples_leaf':[1,3,6]}),
      'gradient_boosting':(GradientBoostingRegressor(random_state=42),{'model__n_estimators':[100,200],'model__learning_rate':[0.03,0.1],'model__max_depth':[2,3,4]})}
    cv=KFold(n_splits=3,shuffle=True,random_state=42)
    best=None;best_score=float('inf');results={}
    for name,(est,params) in choices.items():
        search=RandomizedSearchCV(Pipeline([('preprocess',prep),('model',est)]),params,n_iter=6,scoring='neg_root_mean_squared_error',cv=cv,n_jobs=-1,random_state=42,refit=True)
        search.fit(X,y)
        score=-search.best_score_
        results[name]={'cv_rmse':round(float(score),4),'params':search.best_params_}
        print(name,results[name])
        if score<best_score:best_score=score;best=(name,search.best_estimator_)
    name,model=best
    pred=model.predict(Xt)
    metrics={'best_model':name,'cv_rmse':best_score,'test_rmse':float(np.sqrt(mean_squared_error(yt,pred))),'test_mae':float(mean_absolute_error(yt,pred)),'test_r2':float(r2_score(yt,pred)),'candidates':results,'train_rows':len(train),'test_rows':len(test)}
    Path('artifacts').mkdir(exist_ok=True)
    joblib.dump(model,'artifacts/model.joblib')
    Path('artifacts/metrics.json').write_text(json.dumps(metrics,indent=2))
    model_repo=os.environ['HF_MODEL_REPO'];api=HfApi(token=token)
    api.create_repo(repo_id=model_repo,repo_type='model',exist_ok=True)
    api.upload_folder(folder_path='artifacts',repo_id=model_repo,repo_type='model',commit_message='Register best regression pipeline')
    print(json.dumps(metrics,indent=2))
if __name__=='__main__': main()
