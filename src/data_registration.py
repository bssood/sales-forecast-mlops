import os
from pathlib import Path
import pandas as pd
from huggingface_hub import HfApi
COLUMNS = ['Product_Id','Product_Weight','Product_Sugar_Content','Product_Allocated_Area','Product_Type','Product_MRP','Store_Id','Store_Establishment_Year','Store_Size','Store_Location_City_Type','Store_Type','Product_Store_Sales_Total']
def main():
    path=Path('data/sales_data.csv')
    if not path.exists():
        raise FileNotFoundError('Upload the complete sales dataset as data/sales_data.csv')
    df=pd.read_csv(path)
    missing=set(COLUMNS)-set(df.columns)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    if len(df)<30: raise ValueError('At least 30 actual observations required; sample rows are not a training dataset')
    print('Original dataset:',df.shape,'Missing values:',df.isna().sum().to_dict())
    api=HfApi(token=os.environ['HF_TOKEN'])
    api.create_repo(repo_id=os.environ['HF_DATASET_REPO'],repo_type='dataset',exist_ok=True)
    api.upload_file(path_or_fileobj=str(path),path_in_repo='raw/sales_data.csv',repo_id=os.environ['HF_DATASET_REPO'],repo_type='dataset',commit_message='Register source sales dataset')
    print('Registered raw dataset')
if __name__=='__main__': main()
