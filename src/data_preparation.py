import os
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from huggingface_hub import hf_hub_download, HfApi
TARGET='Product_Store_Sales_Total'
DROP=['Product_Id','Store_Id']
NUMERIC=['Product_Weight','Product_Allocated_Area','Product_MRP','Store_Establishment_Year']
def main():
    repo=os.environ['HF_DATASET_REPO']
    raw=hf_hub_download(repo_id=repo,repo_type='dataset',filename='raw/sales_data.csv',token=os.environ['HF_TOKEN'])
    df=pd.read_csv(raw).drop_duplicates().drop(columns=DROP,errors='ignore')
    for col in NUMERIC+[TARGET]: df[col]=pd.to_numeric(df[col],errors='coerce')
    df=df.dropna(subset=[TARGET]); df=df[df[TARGET]>=0].copy()
    if len(df)<30: raise ValueError('Insufficient valid rows')
    train,test=train_test_split(df,test_size=0.2,random_state=42)
    Path('data').mkdir(exist_ok=True)
    train.to_csv('data/train.csv',index=False);test.to_csv('data/test.csv',index=False)
    api=HfApi(token=os.environ['HF_TOKEN'])
    for name in ['train','test']:
        api.upload_file(path_or_fileobj=f'data/{name}.csv',path_in_repo=f'processed/{name}.csv',repo_id=repo,repo_type='dataset',commit_message=f'Upload {name} split')
    print('Train:',train.shape,'Test:',test.shape)
if __name__=='__main__': main()
