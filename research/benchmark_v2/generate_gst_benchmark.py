#!/usr/bin/env python3
"""Research-only GST-like benchmark; entirely fictional invoices and entities.
Python 3.10+, numpy, pandas. Does not access or change any existing datasets.
"""
import argparse, hashlib, json, math
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

COMPANY_COLUMNS = ['gstin','company_name','registration_date','capital_lakhs','employee_count','business_type','compliance_score','is_shell']
INVOICE_COLUMNS = ['invoice_no','seller_gstin','buyer_gstin','timestamp','taxable_amount','gst_rate','gst_amount','total_amount','has_eway_bill','fraud_category','is_fraud']
TYPES = ['Manufacturing','Wholesale','Retail','Logistics','Services','Construction','Trading_Intermediary']
STATES = ['07','27','29','06','19','33','24','09','10','36']
MOTIFS = ['dyad','chain','cycle','star','community']
# scenario, n, edges, motif mixture, sector focus, seasonality, repeat preference, latent prevalence intercept
CONFIGS = [
 ('General mixed economy',2000,25000,[.58,.14,.09,.10,.09],None,.20,.65,-3.85),
 ('Manufacturing supply networks',2500,35000,[.46,.27,.09,.08,.10],0,.30,.78,-4.00),
 ('Wholesale and retail networks',3000,40000,[.52,.14,.07,.18,.09],1,.55,.75,-4.20),
 ('Services and mixed supplies',1800,20000,[.69,.10,.06,.08,.07],4,.15,.68,-4.20),
 ('Circular network benchmark',2500,30000,[.43,.15,.24,.08,.10],None,.25,.55,-3.65),
 ('Multi-counterparty benchmark',2200,25000,[.43,.13,.08,.26,.10],2,.45,.58,-3.75),
 ('Entity behaviour benchmark',2500,30000,[.53,.17,.10,.10,.10],None,.25,.74,-3.70),
 ('Mixed network activity',3000,40000,[.38,.19,.14,.13,.16],None,.40,.60,-3.65),
 ('Hard-negative network environment',2500,35000,[.38,.18,.20,.13,.11],None,.35,.80,-4.15),
 ('Seasonal demand environment',3000,40000,[.47,.13,.09,.18,.13],2,.75,.72,-4.05),
 ('Unseen community and recurrence mix',2500,30000,[.36,.14,.13,.10,.27],5,.50,.43,-4.00),
 ('Independent shifted stress environment',3500,50000,[.48,.16,.12,.12,.12],6,.65,.52,-3.45),
]
SOURCE_IDS = ['CBIC-171-2022','PIB-2063943','PIB-2144036','Mehta-2022-arXiv-2208.07660']
LETTERS = np.array(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'))
ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'

def sigmoid(x): return 1/(1+np.exp(-x))
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def gstin_like(rng, used):
    # Shape and state prefix match the previous schema; these are NOT usable GSTINs.
    # Intentionally invalid final check character (base-36 Luhn-style).
    while True:
        base = str(rng.choice(STATES))+''.join(rng.choice(LETTERS,5))+str(rng.integers(1000,10000))+str(rng.choice(LETTERS))+'1Z'
        factor=2; total=0
        for c in reversed(base):
            prod=ALPHABET.index(c)*factor; total+=prod//36+prod%36; factor=3-factor
        correct=(-total)%36
        value=base+ALPHABET[(correct+int(rng.integers(1,36)))%36]
        if value not in used:
            used.add(value); return value

def simulate(index, cfg, seed, out, used):
    name,n,e,mix,focus,season,repeat,intercept=cfg
    rng=np.random.default_rng(seed)
    ds=f'dataset_{index:02d}'
    role='train' if index<=8 else ('validation' if index<=10 else 'test')
    begin=pd.Timestamp('2024-01-01' if index<=8 else ('2025-01-01' if index<=10 else '2026-01-01'))
    days=365
    sector_p=np.array([.20,.18,.17,.10,.16,.08,.11])
    if focus is not None:
        sector_p*=.62; sector_p[focus]+=.38
    sector=rng.choice(len(TYPES),n,p=sector_p)
    group=rng.integers(0,max(20,n//45),n)
    groups={g:np.flatnonzero(group==g) for g in np.unique(group)}
    # Latent business scale, continuity, and operational capacity; not exported.
    scale=rng.normal(0,1,n)
    continuity=rng.normal(0,1,n)
    capacity=.55*scale+.50*continuity+rng.normal(0,.80,n)
    hidden_entity=rng.normal(0,1,n)
    # Persistent operational profile: a shared cause of risk and observable activity,
    # not a field set according to the fraud label. This creates a learnable,
    # noisy longitudinal signal without making any one column a rule.
    operational=rng.normal(0,1,n)
    group_context=rng.normal(0,.6,int(group.max())+1)
    operating_pressure=.65*operational+.35*hidden_entity+.40*group_context[group]
    shell_p=sigmoid(-2.75-.42*capacity-.42*continuity+.55*hidden_entity+.45*operating_pressure)
    shell=rng.binomial(1,shell_p)
    age=np.clip(np.exp(6.7+.25*continuity+rng.normal(0,.90,n)),12,6500).astype(int)
    capital=np.clip(np.exp(4.35+.7*scale+.24*capacity+rng.normal(0,.80,n)),.2,6000)
    staff=np.clip(np.rint(np.exp(2.9+.6*scale+.32*capacity+rng.normal(0,.75,n))-1),0,1200).astype(int)
    compliance=np.clip(7.5+.35*continuity+.18*capacity+rng.normal(0,1.4,n),.5,10)
    ids=np.array([gstin_like(rng,used) for _ in range(n)])
    name_ids=rng.permutation(n)
    companies=pd.DataFrame(dict(gstin=ids,company_name=[f'Synthetic Enterprise {index:02d}-{i:05d}' for i in name_ids],
        registration_date=(begin-pd.to_timedelta(age,unit='D')).strftime('%d-%m-%Y'),
        capital_lakhs=np.round(capital,2),employee_count=staff,business_type=np.array(TYPES)[sector],
        compliance_score=np.round(compliance,1),is_shell=shell),columns=COMPANY_COLUMNS)
    # Repeated trading relationships, regional communities, unequal activity.
    activity=np.clip(np.exp(.48*scale+.38*continuity+.32*operating_pressure+rng.normal(0,.65,n)),.10,12)
    p=activity/activity.sum()
    anchors=rng.choice(n,size=e,p=p)
    partner_pool=[]
    for u in range(n):
        local=groups[group[u]]; local=local[local!=u]
        candidates=rng.choice(local,min(len(local),int(rng.integers(2,9))),replace=False).tolist()
        candidates+=rng.choice(n,3,replace=False).tolist()
        partner_pool.append(np.array(list(set(candidates)-{u}),dtype=int))
    # Compatible business-type pair preference; soft instead of deterministic.
    affinity=np.array([[2,4,2,1,1,2,3],[2,2,4,1,1,1,3],[1,1,2,1,1,1,1],
        [2,2,2,2,2,2,2],[2,2,2,2,2,2,2],[1,2,1,2,1,2,2],[3,3,3,1,1,2,3]])
    def partner(u, banned=()):
        forbidden=set(banned)|{u}
        if rng.random()<repeat and len(partner_pool[u]):
            cand=partner_pool[u]; cand=cand[~np.isin(cand,list(forbidden))]
            if len(cand):
                w=affinity[sector[u],sector[cand]]*activity[cand]; return int(rng.choice(cand,p=w/w.sum()))
        if rng.random()<.58:
            cand=groups[group[u]]; cand=cand[~np.isin(cand,list(forbidden))]
            if len(cand):
                w=activity[cand]*affinity[sector[u],sector[cand]]; return int(rng.choice(cand,p=w/w.sum()))
        v=int(rng.integers(n))
        while v in forbidden: v=int(rng.integers(n))
        return v
    # Shared event population: both classes can originate in every motif.
    months=np.arange(12)
    demand=1+season*np.cos(2*np.pi*(months-(index+2)%12)/12)
    demand=demand/demand.sum()
    seller=[];buyer=[];seconds=[];amount=[];rate=[];eway=[];labels=[];categories=[]
    motif_counts=Counter(); event_counts=Counter()
    sector_base=np.array([12.25,11.95,10.75,11.1,11.5,12.15,11.85])
    rate_probs=np.array([[.12,.20,.53,.15],[.16,.22,.48,.14],[.30,.25,.38,.07],[.15,.12,.68,.05],[.10,.10,.76,.04],[.08,.18,.69,.05],[.18,.21,.48,.13]])
    while len(seller)<e:
        m=str(rng.choice(MOTIFS,p=mix))
        remaining=e-len(seller)
        u=int(anchors[len(seller)])
        k=min(remaining, int(rng.integers(1,6) if m=='dyad' else rng.integers(3,10)))
        if k<3: m='dyad'
        if m=='dyad':
            v=partner(u); pairs=[(u,v)]*k
        elif m=='star':
            nodes=[] 
            for _ in range(k): nodes.append(partner(u,nodes))
            pairs=[(u,v) for v in nodes] if rng.random()<.72 else [(v,u) for v in nodes]
        elif m=='cycle':
            nodes=[u]
            for _ in range(k-1): nodes.append(partner(nodes[-1],nodes))
            pairs=list(zip(nodes,nodes[1:]+nodes[:1]))
        elif m=='chain':
            nodes=[u]
            for _ in range(k): nodes.append(partner(nodes[-1],nodes))
            pairs=list(zip(nodes[:-1],nodes[1:]))
        else:
            nodes=[u]
            for _ in range(min(k,4)): nodes.append(partner(u,nodes))
            pairs=[]
            for j in range(k):
                a,b=rng.choice(nodes,2,replace=False); pairs.append((int(a),int(b)))
        nodes=np.unique(pairs)
        # Hidden simulated supply/operational context. Labels are scenario ground
        # truth, not a rule on observable invoice fields or a legal finding.
        # All motif families contain normal events and positive events.
        context=rng.normal(0,1.0)+.75*operating_pressure[u]+.25*group_context[group[u]]
        # Both ordinary and unsupported-supply events may be compact or extended.
        # Shared latent context affects the event-level observation process and
        # the simulated supply-status label, not a class-specific invoice rule.
        motif_risk={'dyad':-.48,'chain':.30,'cycle':.65,'star':.35,'community':.30}[m]
        if index>=11: motif_risk={'dyad':-.10,'chain':.48,'cycle':.30,'star':.15,'community':.55}[m]
        entity_risk=.85*float(shell[nodes].mean())-.35*float(continuity[nodes].mean())+.65*float(operating_pressure[nodes].mean())
        event_risk=sigmoid(intercept+motif_risk+entity_risk+context)
        positive=int(rng.random()<event_risk)
        cat={'cycle':'Circular_Trading','star':'Fake_Invoice_Mill','chain':'Pass_Through','dyad':'Unsupported_Invoice','community':'Unsupported_Network'}[m] if positive else 'Normal'
        # Timestamp pattern drawn from shared event-style mixture, independently of class.
        month=int(rng.choice(months,p=demand))
        day=min(days-2,month*30+int(rng.integers(0,30)))
        t0=day*86400+int(rng.integers(7*3600,22*3600))
        span_days=float(rng.choice([.08,1.5,9,35,90],p=[.14,.18,.30,.27,.11]))
        span_days*=float(np.clip(np.exp(-.32*context+rng.normal(0,.40)),.15,5.0))
        if index in (10,12): span_days*=1.4
        dur=int(min(span_days*86400,days*86400-1-t0))
        offsets=np.sort(rng.integers(0,max(1,dur+1),size=k))
        event_factor=rng.normal(0,.70)
        for j,(a,b) in enumerate(pairs):
            x=float(np.clip(np.exp(sector_base[sector[a]]+.47*scale[a]+.18*scale[b]+event_factor+rng.normal(0,.82)),300,60_000_000))
            r=float(rng.choice([.05,.12,.18,.28],p=rate_probs[sector[a]]))
            # A coarse documentation-presence simulation, NOT GST rule implementation.
            ewprob=sigmoid(.40+.85*(math.log(x)-10.9)-2.1*(sector[a]==4)+.15*(sector[a]==3))
            seller.append(a);buyer.append(b);seconds.append(t0+int(offsets[j]));amount.append(x);rate.append(r)
            eway.append(int(rng.random()<ewprob));labels.append(positive);categories.append(cat)
            motif_counts[(m,positive)]+=1
        event_counts[(m,positive)]+=1
    # Monetary arithmetic is correct in both classes; sporadic recording noise
    # independent of ground truth (both positives and negatives can have it).
    a_cents=np.rint(np.array(amount)*100).astype(np.int64)
    rates=np.array(rate); tax_cents=np.rint(a_cents*rates).astype(np.int64)
    noise=rng.random(e)<(.012+.002*(index%4))
    tax_cents[noise]=np.maximum(0,tax_cents[noise]+rng.choice([-1,1],noise.sum())*rng.integers(6,5000,noise.sum()))
    order=rng.permutation(e)
    # IDs do not reveal event order, label, category or split.
    inv_ids=np.array([f'INV{index:02d}{v:08d}' for v in order])
    invoices=pd.DataFrame(dict(invoice_no=inv_ids,seller_gstin=ids[seller],buyer_gstin=ids[buyer],
        timestamp=(begin+pd.to_timedelta(seconds,unit='s')).strftime('%Y-%m-%d %H:%M:%S'),
        taxable_amount=a_cents/100,gst_rate=rates,gst_amount=tax_cents/100,total_amount=(a_cents+tax_cents)/100,
        has_eway_bill=eway,fraud_category=categories,is_fraud=labels),columns=INVOICE_COLUMNS)
    companies=companies.sample(frac=1,random_state=seed).reset_index(drop=True)
    invoices=invoices.sort_values(['timestamp','invoice_no']).reset_index(drop=True)
    folder=out/ds;folder.mkdir()
    companies.to_csv(folder/'companies.csv',index=False)
    invoices.to_csv(folder/'invoices.csv',index=False)
    meta=dict(dataset=ds,scenario=name,seed=seed,role=role,synthetic=True,companies=n,invoices=e,
        shells=int(shell.sum()),fraud_invoices=int(sum(labels)),fraud_prevalence=float(np.mean(labels)),
        shell_prevalence=float(shell.mean()),start=str(begin.date()),end=str((begin+pd.Timedelta(days=days-1)).date()),
        parameters=dict(motif_probabilities=dict(zip(MOTIFS,mix)),sector_focus=None if focus is None else TYPES[focus],
            seasonality=season,repeat_preference=repeat,latent_risk_intercept=intercept),
        event_counts={m:{'normal':event_counts[m,0],'fraud':event_counts[m,1]} for m in MOTIFS},
        motif_invoice_counts={m:{'normal':motif_counts[m,0],'fraud':motif_counts[m,1]} for m in MOTIFS},
        hard_negative_definition='Normal edges in deliberately generated chain, cycle, star or community events.',
        hard_negative_invoices=sum(motif_counts[m,0] for m in MOTIFS if m!='dyad'),
        sources=SOURCE_IDS,notes='Synthetic benchmark assumptions, not verified GST prevalence or tax-law rules. Fraud category and shell status are labels, not predictors.',
        sha256={f:sha(folder/f) for f in ['companies.csv','invoices.csv']})
    (folder/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return meta

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='gst_benchmark_v2')
    parser.add_argument('--seed',type=int,default=4202801)
    args=parser.parse_args()
    out=Path(args.output)
    if out.exists(): raise SystemExit(f'Refusing to overwrite existing directory: {out}')
    out.mkdir(parents=True)
    seeds=np.random.SeedSequence(args.seed).generate_state(12)
    used=set()
    rows=[]
    for i,cfg in enumerate(CONFIGS,1):
        m=simulate(i,cfg,int(seeds[i-1]),out,used);rows.append(m)
        print(m['dataset'],m['companies'],m['invoices'],m['fraud_invoices'],flush=True)
    summary=pd.DataFrame([{k:m[k] for k in ['dataset','scenario','role','seed','companies','invoices','shells','fraud_invoices','fraud_prevalence','shell_prevalence','hard_negative_invoices']} for m in rows])
    summary.to_csv(out/'summary.csv',index=False)
    (out/'manifest.json').write_text(json.dumps({'generator_version':'2.1','master_seed':args.seed,'company_schema':COMPANY_COLUMNS,'invoice_schema':INVOICE_COLUMNS,'datasets':rows},indent=2),encoding='utf-8')
if __name__=='__main__': main()
