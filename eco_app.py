import io,time
import pandas as pd
import streamlit as st

LABELS=['favour','against','neutral']
def normalize(x):
    return {'0':'favour','1':'neutral','2':'against','favor':'favour','favour':'favour','in_favour':'favour','against':'against','none':'neutral','neutral':'neutral'}.get(str(x).strip().lower())
def predict(texts, status):
    import os, threading
    from huggingface_hub import snapshot_download
    from src.config import path, LABELS as model_labels
    from src.pipeline import (rows_from_texts, needed_components, check_model_files,
        load_models, run_pipeline, final_prediction, TransformerComponent)
    import numpy as np
    import torch
    start=time.monotonic()
    components=needed_components('transformers', use_llm=False)
    with inference_lock():
        torch.set_num_threads(2)
        if check_model_files(components, True):
            status.update(label='Downloading trained weights…')
            snapshot_download(repo_id='harshit126/ecoconsensus-weights', local_dir=path('finetuned'),
                allow_patterns=['muril_lora/*','indicbert_lora/*','baselines/*','meta/*'])
        models=load_models(components, need_meta=True)
        rows=rows_from_texts(texts)
        def sequential(names, df, device, log):
            out={}
            valid=~df['empty'].to_numpy(dtype=bool)
            for name in names:
                status.update(label=f'Running {name}…')
                probs=np.full((len(df),3),np.nan,dtype=np.float32)
                if valid.any():
                    comp=TransformerComponent(name, 'cpu', batch_size=4)
                    try:
                        probs[valid]=comp.predict_proba(df.loc[valid,'claim'].tolist(),df.loc[valid,'comment'].tolist())
                    finally:
                        comp.unload()
                out[name]=probs
            return out
        res=run_pipeline(rows, models, components, device='cpu', transformer_fn=sequential)
        ids,_=final_prediction(res,'transformers')
        pred=[model_labels[int(i)] for i in ids]
    return pred,{}, {'elapsed':round(time.monotonic()-start,2)}

@st.cache_resource
def inference_lock():
    import threading
    return threading.Lock()

def evaluate(gold,pred):
    pairs=[(normalize(a),b) for a,b in zip(gold,pred) if normalize(a) is not None]
    if not pairs:return None
    cm=pd.DataFrame(0,index=LABELS,columns=LABELS)
    for a,b in pairs:cm.loc[a,b]+=1
    rows=[]
    for k in LABELS:
        tp=cm.loc[k,k]; p=tp/max(1,cm[k].sum()); r=tp/max(1,cm.loc[k].sum()); rows.append([p,r,2*p*r/(p+r) if p+r else 0])
    return sum(cm.loc[k,k] for k in LABELS)/len(pairs),pd.DataFrame(rows,index=LABELS,columns=['Precision','Recall','F1']),cm,len(pairs)

st.set_page_config(page_title='Climate stance – trained models',page_icon='🌍')
st.title('🌍 Multilingual Climate Stance Detection')
st.caption('Fine-tuned multilingual transformer ensemble · EcoConsensus integration')
st.caption('Upload a CSV to classify comments as Favour, Against or Neutral.')
file=st.file_uploader('Upload CSV',type=['csv'])
if file:
    df=pd.read_csv(file); cols=list(df.columns)
    textcol=st.selectbox('Comment column',cols,index=cols.index('text') if 'text' in cols else 0)
    opts=['(none)']+cols; goldcol=st.selectbox('Ground truth',opts,index=opts.index('stance') if 'stance' in opts else 0)
    if st.button('Classify file',type='primary'):
        try:
            with st.status('Running trained models…',expanded=True) as status:
                pred,res,job=predict(df[textcol].fillna('').astype(str).tolist(),status)
                status.update(label='Classification complete',state='complete')
            df['prediction']=pred
            st.subheader('Summary'); cs=st.columns(3)
            for c,k in zip(cs,LABELS): c.metric(k.title(),pred.count(k))
            st.caption(f"Processing time: {job['elapsed']} seconds")
            if goldcol!='(none)':
                ev=evaluate(df[goldcol],pred)
                if ev:
                    acc,m,cm,n=ev; st.subheader('Evaluation'); a,b=st.columns(2); a.metric('Accuracy',f'{acc:.2%}'); b.metric('Macro-F1',f"{m.F1.mean():.2%}"); st.caption(f'{n} labelled rows'); st.dataframe(m); st.write('Confusion matrix (actual rows, predicted columns)'); st.dataframe(cm)
            st.subheader('Per comment'); st.dataframe(df); st.download_button('Download predictions',df.to_csv(index=False).encode('utf-8-sig'),'predictions.csv')
        except Exception as e: st.error(str(e))
