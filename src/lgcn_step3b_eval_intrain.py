import os, json, math
import numpy as np
import pandas as pd
import torch
from collections import defaultdict
from random import Random

FINAL = "data_final"
ART   = "data_ready/lgcn_artifacts"

# ---------- load embeddings & maps ----------
U = torch.load(os.path.join(ART, "user_emb.pt")).float()   # (M, d)
I = torch.load(os.path.join(ART, "item_emb.pt")).float()   # (A, d)
with open(os.path.join(ART, "maps.json"), "r") as f:
    maps = json.load(f)
M, A = maps["M"], maps["A"]

mashup_list = np.load(os.path.join(ART, "mashup_list.npy"))
api_list    = np.load(os.path.join(ART, "api_list.npy"))
m2idx = {int(m): i for i, m in enumerate(mashup_list.tolist())}
a2idx = {int(a): i for i, a in enumerate(api_list.tolist())}
idx2a = {i: int(a) for i, a in enumerate(api_list.tolist())}

# ---------- load data ----------
train = pd.read_csv(os.path.join(FINAL, "train_edges.csv"))
popdf = pd.read_csv(os.path.join(FINAL, "api_popularity.csv"))  # pop_raw, pop_bin
simdf = pd.read_csv(os.path.join(FINAL, "api_similarity.csv"))  # api_id1, api_id2, sim_score

# positives per train user (internal indices)
pos_per_user = defaultdict(set)
for _, r in train.iterrows():
    u = m2idx.get(int(r.mashup_id))
    a = a2idx.get(int(r.api_id))
    if u is not None and a is not None:
        pos_per_user[u].add(a)

# ---------- API-API similarity (internal) ----------
sim_neighbors = defaultdict(dict)
for _, r in simdf.iterrows():
    a1, a2, s = int(r.api_id1), int(r.api_id2), float(r.sim_score)
    if a1 in a2idx and a2 in a2idx:
        i = a2idx[a1]; j = a2idx[a2]
        sim_neighbors[i][j] = s
        sim_neighbors[j][i] = s

def api_sim(i, j):
    if i == j: return 1.0
    return sim_neighbors[i].get(j, 0.0)

# ---------- popularity dict ----------
pop_raw = {int(r.api_id): int(r.pop_raw) if not np.isnan(r.pop_raw) else 0 for _, r in popdf.iterrows()}

# def dampen(scores_np, lambda_pop=1.0):
#     pops = np.array([pop_raw.get(idx2a[i], 0) for i in range(A)], dtype=np.float32)
#     denom = 1.0 + np.log1p(pops) * lambda_pop
#     return scores_np / denom
def dampen(scores_np, cand_idx, lambda_pop=1.0):
    # cand_idx: np.array of internal api indices for which scores_np is computed
    pops_all = np.array([pop_raw.get(idx2a[i], 0) for i in range(A)], dtype=np.float32)
    denom = 1.0 + np.log1p(pops_all[cand_idx]) * lambda_pop
    return scores_np / denom

def mmr(pool_idx, pool_scores, K=10, lam=0.7):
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

# ---------- scoring ----------
#I_T = I.t().contiguous()
def score_user(u_idx):
    # I: (A, d), U[u_idx]: (d,)  -> scores: (A,)
    return torch.mv(I, U[u_idx]).detach().cpu().numpy()

# ---------- metrics ----------
def recall_at_k(true_items, pred_items, k):
    if not true_items: return 0.0
    return len(set(true_items) & set(pred_items[:k])) / len(set(true_items))

def precision_at_k(true_items, pred_items, k):
    if k == 0: return 0.0
    return len(set(true_items) & set(pred_items[:k])) / float(k)

def ild_at_k(pred_items):
    if len(pred_items) < 2: return 0.0
    sims = []
    for i in range(len(pred_items)):
        for j in range(i+1, len(pred_items)):
            sims.append(api_sim(pred_items[i], pred_items[j]))
    sims = np.array(sims, dtype=np.float32)
    return float(np.mean(1.0 - sims)) if sims.size > 0 else 0.0

def tail_percent(pred_items):
    if not pred_items: return 0.0
    tail = 0
    for api_idx in pred_items:
        rid = idx2a[int(api_idx)]
        row = popdf.loc[popdf["api_id"] == rid]
        if row.empty:
            tail += 1
        else:
            pb = str(row.iloc[0]["pop_bin"])
            if pb == "tail" or pb == "nan":
                tail += 1
    return tail / len(pred_items)

# ---------- leave-one-out evaluation on TRAIN ----------
def evaluate_intrain(K=10, lambda_pop=1.0, lam_mmr=0.7, seed=42):
    rng = Random(seed)
    users = [u for u, s in pos_per_user.items() if len(s) >= 2]
    recalls_raw, prec_raw, ild_raw, tail_raw = [], [], [], []
    recalls_fd,  prec_fd,  ild_fd,  tail_fd  = [], [], [], []

    for u in users:
        pos = sorted(list(pos_per_user[u]))
        hold = rng.choice(pos)               # one positive as hold-out
        keep = set(pos); keep.discard(hold)  # kept positives (observed)

        scores = score_user(u)
        # mask: don't recommend kept positives
        mask = np.ones(A, dtype=bool)
        if keep:
            mask[list(keep)] = False
        cand = np.arange(A, dtype=int)[mask]
        if cand.size == 0: 
            continue
        base_scores = scores[cand]

        # (A) raw LightGCN (no fairness/diversity)
        top_pool = min(200, cand.size)
        top_idx = np.argpartition(-base_scores, kth=top_pool-1)[:top_pool]
        raw_ranked = cand[top_idx]
        raw_ranked = raw_ranked[np.argsort(-base_scores[top_idx])]
        raw_pred = raw_ranked[:K].tolist()

        # (B) fairness + diversity
        damp = dampen(base_scores, cand, lambda_pop=lambda_pop)
        top_idx2 = np.argpartition(-damp, kth=top_pool-1)[:top_pool]
        pool_c = cand[top_idx2]
        pool_s = damp[top_idx2]
        fd_pred = mmr(pool_c, pool_s, K=K, lam=lam_mmr)

        true_list = [hold]  # 1 held-out item

        recalls_raw.append(recall_at_k(true_list, raw_pred, K))
        prec_raw.append(precision_at_k(true_list, raw_pred, K))
        ild_raw.append(ild_at_k(raw_pred))
        tail_raw.append(tail_percent(raw_pred))

        recalls_fd.append(recall_at_k(true_list, fd_pred, K))
        prec_fd.append(precision_at_k(true_list, fd_pred, K))
        ild_fd.append(ild_at_k(fd_pred))
        tail_fd.append(tail_percent(fd_pred))

    def avg(x): 
        return float(np.mean(x)) if len(x) else float("nan")

    print(f"Users evaluated (in-train LOO): {len(users)}")
    print(f"[RAW] Recall@{K}: {avg(recalls_raw):.4f}  Precision@{K}: {avg(prec_raw):.4f}  ILD@{K}: {avg(ild_raw):.4f}  Tail%: {avg(tail_raw)*100:.2f}%")
    print(f"[FD ] Recall@{K}: {avg(recalls_fd):.4f}  Precision@{K}: {avg(prec_fd):.4f}  ILD@{K}: {avg(ild_fd):.4f}  Tail%: {avg(tail_fd)*100:.2f}%")

if __name__ == "__main__":
    # try lambda_pop=1.0 (moderate bias control), lam_mmr=0.7 (balance relevance/diversity)
    evaluate_intrain(K=10, lambda_pop=1.0, lam_mmr=0.7, seed=42)
