import os, json
import numpy as np
import pandas as pd
import torch
from collections import defaultdict

FINAL = "data_final"
ART   = "data_ready/lgcn_artifacts"

# ---- Use same params you chose ----
K = 10
ALPHA = 1.0
BETA  = 0.2
LAM_MMR = 0.8
TOP_POOL = 200

# ---- Load embeddings & maps ----
U = torch.load(os.path.join(ART, "user_emb.pt")).float()
I = torch.load(os.path.join(ART, "item_emb.pt")).float()
with open(os.path.join(ART, "maps.json"), "r") as f:
    maps = json.load(f)
M, A = maps["M"], maps["A"]

mashup_list = np.load(os.path.join(ART, "mashup_list.npy"))
api_list    = np.load(os.path.join(ART, "api_list.npy"))
m2idx = {int(m): i for i, m in enumerate(mashup_list.tolist())}
a2idx = {int(a): i for i, a in enumerate(api_list.tolist())}
idx2a = {i: int(a) for i, a in enumerate(api_list.tolist())}

# ---- Data ----
train = pd.read_csv(os.path.join(FINAL, "train_edges.csv"))
popdf = pd.read_csv(os.path.join(FINAL, "api_popularity.csv"))
simdf = pd.read_csv(os.path.join(FINAL, "api_similarity.csv"))
bins  = pd.read_csv(os.path.join(ART, "api_popularity_train_bins.csv"))

pop_raw = {int(r.api_id): int(r.pop_raw) if pd.notna(r.pop_raw) else 0 for _, r in popdf.iterrows()}
train_bin = {int(r.api_id): str(r.pop_bin_train) for _, r in bins.iterrows()}

# similarity dict
from collections import defaultdict as dd
sim_neighbors = dd(dict)
for _, r in simdf.iterrows():
    a1,a2,s = int(r.api_id1), int(r.api_id2), float(r.sim_score)
    if a1 in a2idx and a2 in a2idx:
        i=a2idx[a1]; j=a2idx[a2]
        sim_neighbors[i][j] = s
        sim_neighbors[j][i] = s

def api_sim(i,j):
    if i==j: return 1.0
    return sim_neighbors[i].get(j, 0.0)

# positives per user
pos_per_user = defaultdict(set)
for _, r in train.iterrows():
    u = m2idx.get(int(r.mashup_id))
    a = a2idx.get(int(r.api_id))
    if u is not None and a is not None:
        pos_per_user[u].add(a)

def score_user(u_idx):
    return torch.mv(I, U[u_idx]).detach().cpu().numpy()

def adjust_scores(base_scores, cand_idx, alpha, beta):
    pops  = np.array([pop_raw.get(idx2a[i], 0) for i in cand_idx], dtype=np.float32)
    tails = np.array([1.0 if train_bin.get(idx2a[i], "head")=="tail" else 0.0 for i in cand_idx], dtype=np.float32)
    denom = np.power(1.0 + np.log1p(pops), float(alpha))
    return (base_scores / denom) + float(beta) * tails

def mmr(pool_idx, pool_scores, K, lam):
    selected, remaining = [], set(pool_idx.tolist())
    score_map = {int(i): float(s) for i, s in zip(pool_idx, pool_scores)}
    if not remaining: return []
    first = int(max(remaining, key=lambda x: score_map[x]))
    selected.append(first); remaining.remove(first)
    while len(selected) < K and remaining:
        best, bestval = None, -1e9
        for j in list(remaining):
            max_sim = 0.0
            for i in selected:
                max_sim = max(max_sim, api_sim(i, j))
            val = lam * score_map[j] - (1.0 - lam) * max_sim
            if val > bestval:
                bestval, best = val, j
        selected.append(int(best)); remaining.remove(best)
    return selected

# export recommendations for all train users
rows = []
for u_idx in range(M):
    base = score_user(u_idx)
    keep = pos_per_user.get(u_idx, set())
    mask = np.ones(A, dtype=bool)
    if keep: mask[list(keep)] = False
    cand = np.arange(A, dtype=int)[mask]
    if cand.size == 0: 
        continue
    b = base[cand]
    adj = adjust_scores(b, cand, ALPHA, BETA)
    top_pool = min(TOP_POOL, cand.size)
    idx = np.argpartition(-adj, kth=top_pool-1)[:top_pool]
    pool_c = cand[idx]; pool_s = adj[idx]
    rec = mmr(pool_c, pool_s, K, LAM_MMR)
    # write as rows
    u_real = int(mashup_list[u_idx])
    for rank, api_idx in enumerate(rec, start=1):
        a_real = idx2a[int(api_idx)]
        rows.append({"mashup_id": u_real,
                     "api_id": a_real,
                     "rank": rank,
                     "bin_train": train_bin.get(a_real, "head")})

out_recs = pd.DataFrame(rows)
os.makedirs(FINAL, exist_ok=True)
out_csv = os.path.join(FINAL, "recs_tailboost_top10.csv")
out_recs.to_csv(out_csv, index=False)

# quick summary
summary = out_recs.groupby("bin_train")["api_id"].count() / (len(out_recs))
print("Saved:", out_csv)
print("Share of recs by TRAIN bin:\n", (summary*100).round(2).astype(str) + "%")
