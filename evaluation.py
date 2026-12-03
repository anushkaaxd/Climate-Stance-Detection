LABELS=('in_favour','against','neutral')
def normalize(v):
    return {'favour':'in_favour','favor':'in_favour','in_favour':'in_favour','in_favor':'in_favour','against':'against','none':'neutral','neutral':'neutral'}.get(str(v).strip().lower().replace(' ','_'))
def metrics(y,p):
    cm=[[sum(a==i and b==j for a,b in zip(y,p)) for j in LABELS] for i in LABELS]
    pr=[];re=[];f=[]
    for i in range(3):
        t=cm[i][i]; a=sum(cm[i]); b=sum(r[i] for r in cm)
        pr.append(t/b if b else 0);re.append(t/a if a else 0);f.append(2*t/(a+b) if a+b else 0)
    return {'Accuracy':sum(cm[i][i] for i in range(3))/len(y),'Macro precision':sum(pr)/3,'Macro recall':sum(re)/3,'Macro F1':sum(f)/3},cm
