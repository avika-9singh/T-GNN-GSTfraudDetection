#!/usr/bin/env python3
"""Deterministic independent-environment evaluation; no identifiers/labels in X."""
import argparse, json, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve, accuracy_score,
    precision_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix)

C=['gstin','company_name','registration_date','capital_lakhs','employee_count','business_type','compliance_score','is_shell']
I=['invoice_no','seller_gstin','buyer_gstin','timestamp','taxable_amount','gst_rate','gst_amount','total_amount','has_eway_bill','fraud_category','is_fraud']
FORBIDDEN={'gstin','invoice_no','seller_gstin','buyer_gstin','company_name','fraud_category','is_fraud','is_shell','dataset','role'}
TYPES=['Manufacturing','Wholesale','Retail','Logistics','Services','Construction','Trading_Intermediary']

def history_features(s,b,t,a,n):
    """For every invoice, features use strictly earlier edges, never current/future edges or labels.
    Equal-timestamp edges are scored together before any of them update history.
    """
    out=np.zeros(n);inc=np.zeros(n);tot=np.zeros(n);latest=np.full(n,-1,dtype=np.int64)
    outgoing=[set() for _ in range(n)]; incoming=[set() for _ in range(n)]
    pair=defaultdict(int);pair_amt=defaultdict(float)
    f=np.zeros((len(s),12),dtype=np.float32)
    k=0
    while k<len(s):
        j=k+1
        while j<len(s) and t[j]==t[k]:j+=1
        for z in range(k,j):
            u,v=int(s[z]),int(b[z]); uv=(u,v)
            f[z]=[np.log1p(out[u]),np.log1p(inc[u]),np.log1p(out[v]),np.log1p(inc[v]),
                  np.log1p(len(outgoing[u])),np.log1p(len(incoming[v])),np.log1p(pair[uv]),
                  np.log1p(pair[v,u]),np.log1p(len(outgoing[v]&incoming[u])),
                  np.log1p((t[z]-latest[u])/3600) if latest[u]>=0 else -1,
                  np.log1p((t[z]-latest[v])/3600) if latest[v]>=0 else -1,
                  np.log1p(a[z])-np.log1p(pair_amt[uv]/pair[uv]) if pair[uv] else 0]
        for z in range(k,j):
            u,v=int(s[z]),int(b[z]);out[u]+=1;inc[v]+=1;tot[u]+=a[z];latest[u]=latest[v]=t[z]
            outgoing[u].add(v);incoming[v].add(u);pair[u,v]+=1;pair_amt[u,v]+=a[z]
        k=j
    return pd.DataFrame(f,columns=['seller_prior_out','seller_prior_in','buyer_prior_out','buyer_prior_in',
       'seller_prior_partners','buyer_prior_suppliers','prior_pair_count','prior_reverse_count','prior_two_hop_closure',
       'seller_recency','buyer_recency','amount_vs_pair_history'])

def load(folder,meta,global_gstin,global_inv):
    c=pd.read_csv(folder/'companies.csv',dtype={'gstin':str});i=pd.read_csv(folder/'invoices.csv',dtype={'invoice_no':str,'seller_gstin':str,'buyer_gstin':str})
    assert list(c)==C and list(i)==I
    assert c.shape[0]==meta['companies'] and i.shape[0]==meta['invoices']
    assert not c.isna().any().any() and not i.isna().any().any()
    assert c.gstin.is_unique and i.invoice_no.is_unique and c.gstin.str.len().eq(15).all()
    assert not global_gstin.intersection(c.gstin) and not global_inv.intersection(i.invoice_no)
    global_gstin.update(c.gstin);global_inv.update(i.invoice_no)
    assert set(i.seller_gstin)|set(i.buyer_gstin) <= set(c.gstin)
    assert (i.seller_gstin!=i.buyer_gstin).all()
    assert set(i.is_fraud)=={0,1} and set(c.is_shell)=={0,1}
    assert (i.is_fraud==(i.fraud_category!='Normal').astype(int)).all()
    assert i.is_fraud.sum()==meta['fraud_invoices'] and c.is_shell.sum()==meta['shells']
    assert i.has_eway_bill.isin([0,1]).all() and i.gst_rate.isin([.05,.12,.18,.28]).all()
    assert (i.taxable_amount>0).all() and (i.gst_amount>=0).all()
    assert np.allclose(i.total_amount,i.taxable_amount+i.gst_amount,atol=.005,rtol=0)
    assert all(hashlib.sha256((folder/f).read_bytes()).hexdigest()==h for f,h in meta['sha256'].items())
    ts=pd.to_datetime(i.timestamp,format='%Y-%m-%d %H:%M:%S')
    reg=pd.to_datetime(c.registration_date,format='%d-%m-%Y')
    assert ts.is_monotonic_increasing and ts.min()>=pd.Timestamp(meta['start']) and ts.max()<pd.Timestamp(meta['end'])+pd.Timedelta(days=1)
    assert reg.max()<ts.min()
    num=pd.Series(np.arange(len(c)),index=c.gstin)
    s=i.seller_gstin.map(num).to_numpy();b=i.buyer_gstin.map(num).to_numpy()
    t=ts.astype('int64').to_numpy()//10**9
    a=i.taxable_amount.to_numpy(); y=i.is_fraud.to_numpy()
    error=np.abs(i.gst_amount-i.taxable_amount*i.gst_rate)
    node_x=pd.DataFrame({'log_capital':np.log1p(c.capital_lakhs),'log_staff':np.log1p(c.employee_count),
       'compliance':c.compliance_score,'log_age':np.log1p((pd.Timestamp(meta['start'])-reg).dt.days)})
    for typ in TYPES: node_x['type_'+typ]=(c.business_type==typ).astype(float)
    x=pd.DataFrame({'log_amount':np.log1p(a),'gst_rate':i.gst_rate,'log_gst_amount':np.log1p(i.gst_amount),
        'log_total':np.log1p(i.total_amount),'eway':i.has_eway_bill,'gst_mismatch_log':np.log1p(error),
        'gst_mismatch_ratio':error/np.maximum(a,1),'hour_sin':np.sin(ts.dt.hour*2*np.pi/24),
        'hour_cos':np.cos(ts.dt.hour*2*np.pi/24),'month_sin':np.sin(ts.dt.month*2*np.pi/12),
        'month_cos':np.cos(ts.dt.month*2*np.pi/12),'same_state':(i.seller_gstin.str[:2]==i.buyer_gstin.str[:2]).astype(float)})
    for side,idx in [('seller',s),('buyer',b)]:
        for col in node_x: x[side+'_'+col]=node_x[col].to_numpy()[idx]
    hist=history_features(s,b,t,a,len(c))
    # Metamorphic prefix test: truncating all future edges leaves earlier features unchanged.
    cut=len(i)//3
    assert np.array_equal(hist.iloc[:cut].to_numpy(),history_features(s[:cut],b[:cut],t[:cut],a[:cut],len(c)).to_numpy())
    assert not FORBIDDEN.intersection(x.columns) and not FORBIDDEN.intersection(hist.columns)
    assert np.isfinite(x.to_numpy()).all() and np.isfinite(hist.to_numpy()).all()
    # Shell task uses an explicitly fixed observation horizon (first 65% of edges).
    # Predict synthetic shell label after that horizon, not at registration.
    h=int(.65*len(i)); h=np.searchsorted(t,t[h],side='left')
    node_h=node_x.copy()
    for name,idx in [('out',s[:h]),('in',b[:h])]:
        node_h['log_'+name+'_count']=np.log1p(np.bincount(idx,minlength=len(c)))
        node_h['log_'+name+'_value']=np.log1p(np.bincount(idx,weights=a[:h],minlength=len(c)))
        other=b[:h] if name=='out' else s[:h]
        pset=pd.DataFrame({'a':idx,'b':other}).drop_duplicates()
        node_h['log_'+name+'_partners']=np.log1p(np.bincount(pset.a,minlength=len(c)))
    row=dict(dataset=meta['dataset'],scenario=meta['scenario'],role=meta['role'],companies=len(c),invoices=len(i),
      fraud=int(y.sum()),fraud_prevalence=float(y.mean()),shells=int(c.is_shell.sum()),
      shell_prevalence=float(c.is_shell.mean()),hard_negatives=meta['hard_negative_invoices'],
      normal_mismatch_rate=float((error[y==0]>.05).mean()),fraud_mismatch_rate=float((error[y==1]>.05).mean()),
      normal_eway_rate=float(i.loc[y==0,'has_eway_bill'].mean()),fraud_eway_rate=float(i.loc[y==1,'has_eway_bill'].mean()),
      normal_amount_median=float(np.median(a[y==0])),fraud_amount_median=float(np.median(a[y==1])),
      unique_directed_pairs=len(set(zip(s,b))),active_companies=len(set(s)|set(b)),
      validation='PASS')
    return x,pd.concat([x,hist],axis=1),y,node_x,node_h,c.is_shell.to_numpy(),row

def threshold(y,p):
    precision,recall,th=precision_recall_curve(y,p)
    score=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    return float(th[np.argmax(score)]) if len(th) else .5

def metrics(y,p,th,force_normal=False):
    pred=np.zeros_like(y) if force_normal else (p>=th).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(n=len(y),positives=int(y.sum()),prevalence=float(y.mean()),accuracy=accuracy_score(y,pred),
        precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),
        f1=f1_score(y,pred,zero_division=0),pr_auc=average_precision_score(y,p),
        roc_auc=roc_auc_score(y,p),mcc=matthews_corrcoef(y,pred),threshold=th,tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='gst_benchmark_v2');ap.add_argument('--out',default='audit')
    args=ap.parse_args();root=Path(args.data);out=Path(args.out);out.mkdir(exist_ok=True)
    manifest=json.loads((root/'manifest.json').read_text());rows=[];data={}
    g=set();iv=set()
    for m in manifest['datasets']:
        ds=m['dataset']; data[ds]=load(root/ds,m,g,iv); rows.append(data[ds][-1]); print('validated',ds,flush=True)
    assert len(g)==31000 and len(iv)==400000
    pd.DataFrame(rows).to_csv(out/'dataset_quality.csv',index=False)
    roles={r:[m['dataset'] for m in manifest['datasets'] if m['role']==r] for r in ['train','validation','test']}
    assert not(set(roles['train'])&set(roles['test']))
    results=[]; singles=[]; subgroups=[]
    for task,idxs in [('invoice',(0,1,2)),('shell',(3,4,5))]:
        for feature_set,idx in [('static',idxs[0]),('history',idxs[1])]:
            X={r:pd.concat([data[d][idx] for d in ds],ignore_index=True) for r,ds in roles.items()}
            y={r:np.concatenate([data[d][idxs[2]] for d in ds]) for r,ds in roles.items()}
            check_cols=list(X['train']) if feature_set=='static' else [col for col in X['train'] if col not in data[roles['train'][0]][idxs[0]].columns]
            for col in check_cols:
                    est=DecisionTreeClassifier(max_depth=3,min_samples_leaf=75,random_state=73)
                    est.fit(X['train'][[col]],y['train'])
                    p=est.predict_proba(X['test'][[col]])[:,1]
                    singles.append(dict(task=task,feature_set=feature_set,feature=col,pr_auc=average_precision_score(y['test'],p),
                        roc_auc=roc_auc_score(y['test'],p),test_prevalence=float(y['test'].mean())))
            algos=[('logistic',make_pipeline(StandardScaler(),LogisticRegression(max_iter=300,class_weight='balanced',random_state=73))),
                   ('random_forest',RandomForestClassifier(n_estimators=50,max_depth=12,min_samples_leaf=15,max_samples=min(50000,len(y['train'])),n_jobs=4,class_weight='balanced_subsample',random_state=73))]
            if feature_set=='static':
                algos.insert(0,('always_normal',DummyClassifier(strategy='prior')))
            else:
                algos.append(('logistic_permuted_labels',make_pipeline(StandardScaler(),LogisticRegression(max_iter=300,class_weight='balanced',random_state=73))))
            for name,model in algos:
                fit_y=np.random.default_rng(73).permutation(y['train']) if 'permuted' in name else y['train']
                model.fit(X['train'],fit_y)
                pv=model.predict_proba(X['validation'])[:,1]; th=threshold(y['validation'],pv)
                for ds in roles['test']:
                    p=model.predict_proba(data[ds][idx])[:,1]
                    results.append(dict(task=task,features=feature_set,model=name,evaluation=ds,
                        **metrics(data[ds][idxs[2]],p,th,name=='always_normal')))
                p=model.predict_proba(X['test'])[:,1]
                results.append(dict(task=task,features=feature_set,model=name,evaluation='combined_test',
                    **metrics(y['test'],p,th,name=='always_normal')))
                if feature_set=='history' and name in ('logistic','random_forest'):
                    for typ in TYPES:
                        col=('seller_type_' if task=='invoice' else 'type_')+typ
                        mask=X['test'][col].to_numpy()==1
                        if mask.any() and len(np.unique(y['test'][mask]))==2:
                            subgroups.append(dict(task=task,model=name,business_type=typ,
                                **metrics(y['test'][mask],p[mask],th)))
                print(task,feature_set,name,round(results[-1]['pr_auc'],4),flush=True)
    pd.DataFrame(results).to_csv(out/'baseline_metrics.csv',index=False)
    pd.DataFrame(subgroups).to_csv(out/'sector_subgroup_metrics.csv',index=False)
    pd.DataFrame(singles).sort_values(['task','pr_auc'],ascending=[True,False]).to_csv(out/'single_feature_shortcuts.csv',index=False)
    (out/'validation.json').write_text(json.dumps(dict(status='PASS',datasets=len(rows),companies=len(g),invoices=len(iv),
        train=roles['train'],validation=roles['validation'],test=roles['test'],
        checks=['Exact column names/order, expected row counts','Unique global entity and invoice IDs','No missing cells or orphan endpoints or self-loops','Binary labels and category consistency','All registrations precede invoices; chronological order and date bounds','Total equals taxable plus recorded GST within half a paisa','SHA-256 hashes match manifest','No target or raw ID in feature allow-list','Strict earlier-edge history and prefix truncation invariance','Entirely separate dataset roles; preprocessing fit on train only','Threshold chosen on validation only'],
        limitations=['No T-GNN training performed','Synthetic labels depend on simulator assumptions','Permutation test is a diagnostic not proof of no leakage','No real GST cohort fairness or legal compliance validated']),indent=2))
if __name__=='__main__':main()
