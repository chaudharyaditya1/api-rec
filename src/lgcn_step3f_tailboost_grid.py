import os, json
import numpy as np
import pandas as pd
import torch
from collections import defaultdict
from random import Random

FINAL="data_final"; ART="data_ready/lgcn_artifacts"
K=10; TOP_POOL=150; SEED=42
ALPHAS=[0.5,1.0]
BETAS=[0.2,0.3,0.4,0.5]
LAM_MMR=[0.7,0.8]

# ---- load embeddings ----
U=torch.load(os.path.join(ART,"user_emb.pt")).float()
I=torch.load(os.path.join(ART,"item_emb.pt")).float()
with open(os.path.join(ART,"maps.json"),"r") as f: maps=json.load(f)
M,A=maps["M"],maps["A"]

mashup_list=np.load(os.path.join(ART,"mashup_list.npy"))
api_list=np.load(os.path.join(ART,"api_list.npy"))
m2idx={int(m):i for i,m in enumerate(mashup_list.tolist())}
a2idx={int(a):i for i,a in enumerate(api_list.tolist())}
idx2a={i:int(a) for i,a in enumerate(api_list.tolist())}

train=pd.read_csv(os.path.join(FINAL,"train_edges.csv"))
popdf=pd.read_csv(os.path.join(FINAL,"api_popularity.csv"))
simdf=pd.read_csv(os.path.join(FINAL,"api_similarity.csv"))
bins=pd.read_csv(os.path.join(ART,"api_popularity_train_bins.csv"))

pop_raw={int(r.api_id): int(r.pop_raw) if pd.notna(r.pop_raw) else 0 for _,r in popdf.iterrows()}
train_is_tail={int(r.api_id):(str(r.pop_bin_train).lower()=="tail") for _,r in bins.iterrows()}

pos_per_user=defaultdict(set)
for _,r in train.iterrows():
    u=m2idx.get(int(r.mashup_id)); a=a2idx.get(int(r.api_id))
    if u is not None and a is not None: pos_per_user[u].add(a)

sim_neighbors=defaultdict(dict)
for _,r in simdf.iterrows():
    a1,a2,s=int(r.api_id1),int(r.api_id2),float(r.sim_score)
    if a1 in a2idx and a2 in a2idx:
        i=a2idx[a1]; j=a2idx[a2]
        sim_neighbors[i][j]=s; sim_neighbors[j][i]=s

def api_sim(i,j): 
    if i==j: return 1.0
    return sim_neighbors[i].get(j,0.0)

def score_user(u_idx): 
    return torch.mv(I, U[u_idx]).detach().cpu().numpy()

def adjust_scores(base_scores, cand_idx, alpha, beta):
    pops=np.array([pop_raw.get(idx2a[i],0) for i in cand_idx], dtype=np.float32)
    tails=np.array([1.0 if train_is_tail.get(idx2a[i],False) else 0.0 for i in cand_idx], dtype=np.float32)
    denom=np.power(1.0+np.log1p(pops), float(alpha))
    return (base_scores/denom)+float(beta)*tails

def mmr(pool_idx, pool_scores, K, lam):
    sel=[]; rem=set(pool_idx.tolist())
    sm={int(i):float(s) for i,s in zip(pool_idx, pool_scores)}
    if not rem: return []
    first=int(max(rem, key=lambda x: sm[x])); sel.append(first); rem.remove(first)
    while len(sel)<K and rem:
        best=None; bestv=-1e9
        for j in list(rem):
            ms=0.0
            for i in sel: ms=max(ms, api_sim(i,j))
            v=lam*sm[j]-(1.0-lam)*ms
            if v>bestv: bestv=v; best=j
        sel.append(int(best)); rem.remove(best)
    return sel

def rec(true,pred,k):
    if not true: return 0.0
    return len(set(true)&set(pred[:k]))/len(set(true))
def prec(true,pred,k):
    if k==0: return 0.0
    return len(set(true)&set(pred[:k]))/float(k)
def ild(pred):
    if len(pred)<2: return 0.0
    sims=[]
    for i in range(len(pred)):
        for j in range(i+1,len(pred)):
            sims.append(api_sim(pred[i],pred[j]))
    sims=np.array(sims,dtype=np.float32)
    return float(np.mean(1.0-sims)) if sims.size>0 else 0.0
def tailpct(pred):
    if not pred: return 0.0
    t=0
    for i in pred:
        rid=idx2a[int(i)]
        if train_is_tail.get(rid,False): t+=1
    return t/len(pred)

def run(alpha,beta,lam):
    users=[u for u,s in pos_per_user.items() if len(s)>=2]
    rng=Random(SEED)
    rng.shuffle(users); users=users[:min(800,len(users))]  # sample 800 users for speed
    rR,pR,iR,tR=[],[],[],[]
    rF,pF,iF,tF=[],[],[],[]
    for u in users:
        pos=sorted(list(pos_per_user[u])); hold=rng.choice(pos); keep=set(pos); keep.discard(hold)
        base=score_user(u)
        mask=np.ones(A,dtype=bool)
        if keep: mask[list(keep)]=False
        cand=np.arange(A,dtype=int)[mask]
        if cand.size==0: continue
        b=base[cand]
        # RAW
        tp=min(TOP_POOL,cand.size)
        idx=np.argpartition(-b, kth=tp-1)[:tp]
        rr=cand[idx]; rr=rr[np.argsort(-b[idx])]
        raw=rr[:K].tolist()
        # TailBoost
        adj=adjust_scores(b,cand,alpha,beta)
        idx2=np.argpartition(-adj, kth=tp-1)[:tp]
        pc=cand[idx2]; ps=adj[idx2]
        tb=mmr(pc,ps,K,lam)
        true=[hold]
        rR.append(rec(true,raw,K)); pR.append(prec(true,raw,K)); iR.append(ild(raw)); tR.append(tailpct(raw))
        rF.append(rec(true,tb,K));  pF.append(prec(true,tb,K));  iF.append(ild(tb));  tF.append(tailpct(tb))
    avg=lambda x: float(np.mean(x)) if x else float("nan")
    return dict(alpha=alpha,beta=beta,lam_mmr=lam,
                RAW_Recall=avg(rR), RAW_Prec=avg(pR), RAW_ILD=avg(iR), RAW_Tail=avg(tR)*100.0,
                TB_Recall=avg(rF),  TB_Prec=avg(pF),  TB_ILD=avg(iF),  TB_Tail=avg(tF)*100.0,
                Users=len(users))

if __name__=="__main__":
    rows=[]
    for a in ALPHAS:
        for b in BETAS:
            for lm in LAM_MMR:
                res=run(a,b,lm)
                rows.append(res)
                print(res, flush=True)
    df=pd.DataFrame(rows)
    print("\nSummary:")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
