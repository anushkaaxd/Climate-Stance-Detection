import io,time
from urllib.request import Request,urlopen
import json
import pandas as pd
import streamlit as st
import requests

BASE='http://127.0.0.1:7860'
LABELS=['favour','against','neutral']
def normalize(x):
    return {'0':'favour','1':'neutral','2':'against','favor':'favour','favour':'favour','in_favour':'favour','against':'against','none':'neutral','neutral':'neutral'}.get(str(x).strip().lower())
def call(method,path,**kwargs):
    r=requests.request(method,BASE+path,timeout=60,**kwargs); r.raise_for_status(); return r

def predict(texts, status):
    data=pd.DataFrame({'Id':range(1,len(texts)+1),'text':texts})
    h=call('GET','/health').json()
    if h['models']!='ready': raise RuntimeError('Backend models not ready: '+str(h.get('models_error') or h['models']))
    upload=call('POST','/inspect',files={'file':('input.csv',data.to_csv(index=False).encode('utf-8'),'text/csv')}).json()
    job=call('POST','/jobs',json={'upload_id':upload['upload_id'],'comment_col':'text','id_col':'Id','confirm_no_labels':True,'output_style':'numeric'}).json()
    jid=job['id']; start=time.monotonic()
    while time.monotonic()-start<900:
        job=call('GET',f'/jobs/{jid}').json()
        status.update(label='Processing comments…')
        if job['status']=='error': raise RuntimeError(job.get('error'))
        if job['status']=='done': break
        time.sleep(1)
    else: raise TimeoutError('Backend job did not finish within 15 minutes')
    result=call('GET',f'/jobs/{jid}/results').json()['results']
    out=pd.read_csv(io.BytesIO(call('GET',f"/jobs/{jid}/files/{result['output_file']}").content),dtype=str)
    if out.Id.duplicated().any() or set(out.Id)!=set(data.Id.astype(str)): raise ValueError('Prediction IDs do not match input')
    pred=out.set_index('Id').loc[data.Id.astype(str),'label'].map(normalize).tolist()
    if any(x is None for x in pred): raise ValueError('Unknown prediction label')
    return pred,result,job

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
