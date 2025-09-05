import os, json
import numpy as np
import pandas as pd
import torch

FINAL = "data_final"
READY = "data_ready"
ART = "data_ready/lgcn_artifacts"
os.makedirs(ART, exist_ok=True)

# 1) load train/val/test
train = pd.read_csv(os.path.join(FINAL, "train_edges.csv"))
val   = pd.read_csv(os.path.join(FINAL, "val_edges.csv"))
test  = pd.read_csv(os.path.join(FINAL, "test_edges.csv"))

# 2) make contiguous ids from TRAIN ONLY
mashup_list = sorted(train["mashup_id"].unique().tolist())
api_list    = sorted(train["api_id"].unique().tolist())

m2idx = {m:i for i,m in enumerate(mashup_list)}
a2idx = {a:i for i,a in enumerate(api_list)}

M = len(m2idx)
A = len(a2idx)
N = M + A

# 3) build COO edges (undirected bipartite)
# edges: mashup i ↔ api j  -> as (u=i, v=M+j) and (v,u) for symmetry
rows, cols = [], []
for _, r in train.iterrows():
    mi = m2idx.get(r["mashup_id"])
    ai = a2idx.get(r["api_id"])
    if mi is None or ai is None: 
        continue
    u = mi
    v = M + ai
    rows += [u, v]
    cols += [v, u]

indices = torch.tensor([rows, cols], dtype=torch.long)
values  = torch.ones(len(rows), dtype=torch.float32)
adj = torch.sparse_coo_tensor(indices, values, size=(N, N))
adj = adj.coalesce()

# 4) normalized adjacency (LightGCN uses D^{-1/2} A D^{-1/2})
deg = torch.sparse.sum(adj, dim=1).to_dense()  # (N,)
deg_inv_sqrt = torch.pow(deg.clamp(min=1.0), -0.5)
r, c = adj.indices()
norm_vals = deg_inv_sqrt[r] * values * deg_inv_sqrt[c]
norm_adj = torch.sparse_coo_tensor(indices, norm_vals, size=(N, N)).coalesce()

# 5) positives per mashup for negatives sampling
pos_per_user = {mi:set() for mi in range(M)}
for _, r in train.iterrows():
    mi = m2idx.get(r["mashup_id"])
    ai = a2idx.get(r["api_id"])
    if mi is not None and ai is not None:
        pos_per_user[mi].add(ai)

# 6) save artifacts
torch.save(norm_adj, os.path.join(ART, "norm_adj.pt"))
np.save(os.path.join(ART, "mashup_list.npy"), np.array(mashup_list, dtype=np.int64))
np.save(os.path.join(ART, "api_list.npy"),    np.array(api_list,    dtype=np.int64))

# mapping json (for decoding later)
with open(os.path.join(ART, "maps.json"), "w", encoding="utf-8") as f:
    json.dump({"M": M, "A": A}, f)

# save positives compactly
# store as list of lists to json
pos_json = {str(k): sorted(list(v)) for k,v in pos_per_user.items()}
with open(os.path.join(ART, "pos_per_user.json"), "w") as f:
    json.dump(pos_json, f)

print("Graph built:")
print(f"M (mashups): {M}, A (apis): {A}, N: {N}")
print("norm_adj.pt saved.")
