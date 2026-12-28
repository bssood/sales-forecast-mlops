import os
import joblib
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download
st.set_page_config(page_title='Sales Revenue Predictor',page_icon='📈')
st.title('Product–Store Sales Revenue Predictor')
st.caption('Predicts total product-store sales revenue; not a dated time-series forecast.')
@st.cache_resource
def load_model():
    repo=os.environ.get('HF_MODEL_REPO')
    if not repo: raise ValueError('HF_MODEL_REPO environment variable is missing')
    return joblib.load(hf_hub_download(repo_id=repo,filename='model.joblib',token=os.environ.get('HF_TOKEN')))
with st.form('prediction'):
    weight=st.number_input('Product weight',min_value=0.0,value=12.66)
    sugar=st.selectbox('Sugar content',['Low Sugar','Regular','No Sugar'])
    area=st.number_input('Allocated display area ratio',min_value=0.0,max_value=1.0,value=0.027,format='%.3f')
    ptype=st.selectbox('Product type',['Frozen Foods','Dairy','Meat','Snack Foods','Hard Drinks','Canned','Soft Drinks','Health and Hygiene','Baking Goods','Bread','Breakfast','Fruits and Vegetables','Household','Seafood','Starchy Foods','Others'])
    mrp=st.number_input('Product MRP',min_value=0.0,value=117.08)
    year=st.number_input('Store establishment year',min_value=1800,max_value=2100,value=2009,step=1)
    size=st.selectbox('Store size',['Small','Medium','High'])
    tier=st.selectbox('Store location city type',['Tier 1','Tier 2','Tier 3'])
    store=st.selectbox('Store type',['Departmental Store','Supermarket Type1','Supermarket Type2','Food Mart'])
    submit=st.form_submit_button('Predict sales')
if submit:
    row=pd.DataFrame([{'Product_Weight':weight,'Product_Sugar_Content':sugar,'Product_Allocated_Area':area,'Product_Type':ptype,'Product_MRP':mrp,'Store_Establishment_Year':year,'Store_Size':size,'Store_Location_City_Type':tier,'Store_Type':store}])
    try:
        prediction=float(load_model().predict(row)[0])
        st.metric('Predicted product-store sales total',f'{max(0,prediction):,.2f}')
        st.caption('Revenue currency is not specified by the supplied dataset.')
    except Exception as exc: st.error(f'Unable to load model or predict: {exc}')
