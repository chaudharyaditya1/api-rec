import os
import json
import numpy as np
import pandas as pd
import torch
from collections import defaultdict
from random import Random

FINAL = "data_final"
ART   = "data_ready/lgcn_artifacts"

# ---- load trained embeddings & maps ----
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

# ---- load data for popularity & similarity ----
train = pd.read_csv(os.path.join(FINAL, "train_edges.csv"))
popdf = pd.read_csv(os.path.join(FINAL, "api_popularity.csv"))
simdf = pd.read_csv(os.path.join(FINAL, "api_similarity.csv"))

# ---- build positives per user (TRAIN, internal indices) ----
pos_per_user = defaultdict(set)
for _, r in train.iterrows():
    u = m2idx.get(int(r.mashup_id))
    a = a2idx.get(int(r.api_id))
    if u is not None and a is not None:
        pos_per_user[u].add(a)

# ---- API-API similarity (internal) ----
sim_neighbors = defaultdict(dict)
for _, r in simdf.iterrows():
    a1, a2, s = int(r.api_id1), int(r.api_id2), float(r.sim_score)
    if a1 in a2idx and a2 in a2idx:
        i = a2idx[a1]; j = a2idx[a2]
        sim_neighbors[i][j] = s
        sim_neighbors[j][i] = s

def api_sim(i, j):
    if i == j:
        return 1.0
    return sim_neighbors[i].get(j, 0.0)

# ---- popularity dict (raw counts from TRAIN) ----
pop_raw = {int(r.api_id): int(r.pop_raw) if pd.notna(r.pop_raw) else 0
           for _, r in popdf.iterrows()}

# ---- helpers ----
def dampen(scores_np, cand_idx, lambda_pop=1.0):
    """
    scores_np: np.array of candidate scores (len = len(cand_idx))
    cand_idx:  np.array of internal item indices
    """
    pops_all = np.array([pop_raw.get(idx2a[i], 0) for i in range(A)], dtype=np.float32)
    denom = 1.0 + np.log1p(pops_all[cand_idx]) * float(lambda_pop)
    return scores_np / denom

def mmr(pool_idx, pool_scores, K=10, lam=0.7):
    """
    MMR re-ranking with similarity penalty.
    pool_idx:    np.array of candidate internal indices
    pool_scores: np.array of scores aligned with pool_idx
    """
    selected = []
    remaining = set(pool_idx.tolist())
    score_map = {int(i): float(s) for i, s in zip(pool_idx, pool_scores)}
    if not remaining:
        return []
    # first pick = highest score
    first = int(max(remaining, key=lambda x: score_map[x]))
    selected.append(first)
    remaining.remove(first)

    while len(selected) < K and remaining:
        best, bestval = None, -1e9
        for j in list(remaining):
            max_sim = 0.0
            for i in selected:
                max_sim = max(max_sim, api_sim(i, j))
            val = lam * score_map[j] - (1.0 - lam) * max_sim
            if val > bestval:
                bestval, best = val, j
        selected.append(int(best))
        remaining.remove(best)
    return selected

def score_user(u_idx):
    """
    LightGCN scoring: dot(U[u], I[:]) = (A,d) @ (d,) -> (A,)
    """
    return torch.mv(I, U[u_idx]).detach().cpu().numpy()

def recall_at_k(true_items, pred_items, k):
    if not true_items:
        return 0.0
    return len(set(true_items) & set(pred_items[:k])) / len(set(true_items))

def precision_at_k(true_items, pred_items, k):
    if k == 0:
        return 0.0
    return len(set(true_items) & set(pred_items[:k])) / float(k)

def ild_at_k(pred_items):
    if len(pred_items) < 2:
        return 0.0
    sims = []
    for i in range(len(pred_items)):
        for j in range(i + 1, len(pred_items)):
            sims.append(api_sim(pred_items[i], pred_items[j]))
    sims = np.array(sims, dtype=np.float32)
    return float(np.mean(1.0 - sims)) if sims.size > 0 else 0.0

def tail_percent(pred_items):
    if not pred_items:
        return 0.0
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

def evaluate_setting(K, lambda_pop, lam_mmr, seed=42):
    rng = Random(seed)
    users = [u for u, s in pos_per_user.items() if len(s) >= 2]

    recR, preR, ildR, tailR = [], [], [], []
    recF, preF, ildF, tailF = [], [], [], []

    for u in users:
        pos = sorted(list(pos_per_user[u]))
        hold = rng.choice(pos)           # one positive as hold-out
        keep = set(pos); keep.discard(hold)

        base = score_user(u)             # (A,)
        mask = np.ones(A, dtype=bool)
        if keep:
            mask[list(keep)] = False     # hide observed positives (except hold)
        cand = np.arange(A, dtype=int)[mask]
        if cand.size == 0:
            continue
        base_scores = base[cand]

        # ----- RAW (no fairness/diversity) -----
        top_pool = min(200, cand.size)
        idx = np.argpartition(-base_scores, kth=top_pool - 1)[:top_pool]
        raw_ranked = cand[idx]
        # full sort within the pool
        order = np.argsort(-base_scores[idx])
        raw_ranked = raw_ranked[order]
        raw_pred = raw_ranked[:K].tolist()

        # ----- Fairness + Diversity -----
        damp = dampen(base_scores, cand, lambda_pop=lambda_pop)
        idx2 = np.argpartition(-damp, kth=top_pool - 1)[:top_pool]
        pool_c = cand[idx2]
        pool_s = damp[idx2]
        fd_pred = mmr(pool_c, pool_s, K=K, lam=lam_mmr)

        true = [hold]
        recR.append(recall_at_k(true, raw_pred, K));  preR.append(precision_at_k(true, raw_pred, K))
        ildR.append(ild_at_k(raw_pred));               tailR.append(tail_percent(raw_pred))
        recF.append(recall_at_k(true, fd_pred, K));   preF.append(precision_at_k(true, fd_pred, K))
        ildF.append(ild_at_k(fd_pred));               tailF.append(tail_percent(fd_pred))

    def avg(x): 
        return float(np.mean(x)) if len(x) else float("nan")

    return {
        "RAW_Recall": avg(recR),
        "RAW_Prec":   avg(preR),
        "RAW_ILD":    avg(ildR),
        "RAW_Tail%":  avg(tailR) * 100.0,
        "FD_Recall":  avg(recF),
        "FD_Prec":    avg(preF),
        "FD_ILD":     avg(ildF),
        "FD_Tail%":   avg(tailF) * 100.0,
    }

if __name__ == "__main__":
    K = 10
    lambda_pop_list = [0.0, 1.0, 2.0]   # popularity dampening strength
    lam_mmr_list    = [0.5, 0.7, 0.9]   # diversity weight in MMR

    rows = []
    for lp in lambda_pop_list:
        for lm in lam_mmr_list:
            res = evaluate_setting(K, lp, lm, seed=42)
            rows.append({"lambda_pop": lp, "lam_mmr": lm, **res})

    df = pd.DataFrame(rows)
    # clean print without escaping
    pd.set_option("display.max_columns", None)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
