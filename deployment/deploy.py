import os
from huggingface_hub import HfApi
api=HfApi(token=os.environ['HF_TOKEN'])
repo=os.environ['HF_SPACE_REPO']
api.create_repo(repo_id=repo,repo_type='space',space_sdk='docker',exist_ok=True)
api.upload_folder(folder_path='deployment',repo_id=repo,repo_type='space',commit_message='Deploy Streamlit Docker app')
api.add_space_variable(repo_id=repo,key='HF_MODEL_REPO',value=os.environ['HF_MODEL_REPO'])
print('Space deployed:',f'https://huggingface.co/spaces/{repo}')
