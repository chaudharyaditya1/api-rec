import os, json
import numpy as np
import pandas as pd
import torch
from collections import defaultdict
from random import Random

# ---------- Paths ----------
FINAL = "data_final"
ART   = "data_ready/lgcn_artifacts"

# ---------- Knobs (tune here) ----------
K = 10             # top-K
ALPHA = 1.0        # popularity dampening power: 0=no damp, 1=default, 2=strong
BETA  = 0.2        # tail boost bonus: 0=no boost, try 0.4~1.0
LAM_MMR = 0.8      # MMR diversity weight: 1.0=relevance only, 0.5=more diversity
TOP_POOL = 200     # candidate pool before MMR
SEED = 42
# ---------------------------------------

# ---------- Load embeddings & maps ----------
U = torch.load(os.path.join(ART, "user_emb.pt")).float()  # (M, d)
I = torch.load(os.path.join(ART, "item_emb.pt")).float()  # (A, d)
with open(os.path.join(ART, "maps.json"), "r") as f:
    maps = json.load(f)
M, A = maps["M"], maps["A"]

mashup_list = np.load(os.path.join(ART, "mashup_list.npy"))
api_list    = np.load(os.path.join(ART, "api_list.npy"))

m2idx = {int(m): i for i, m in enumerate(mashup_list.tolist())}
a2idx = {int(a): i for i, a in enumerate(api_list.tolist())}
idx2a = {i: int(a) for i, a in enumerate(api_list.tolist())}

# ---------- Load data ----------
train = pd.read_csv(os.path.join(FINAL, "train_edges.csv"))

# TRAIN-relative popularity bins (created by lgcn_step3e_train_tail_bins.py)
train_bins = pd.read_csv(os.path.join(ART, "api_popularity_train_bins.csv"))
# tail flag inside TRAIN
train_is_tail = {int(r.api_id): (str(r.pop_bin_train).lower() == "tail") for _, r in train_bins.iterrows()}

# global popularity (for dampening denominator)
popdf = pd.read_csv(os.path.join(FINAL, "api_popularity.csv"))
pop_raw = {int(r.api_id): int(r.pop_raw) if pd.notna(r.pop_raw) else 0 for _, r in popdf.iterrows()}

# API-API similarity (optional for MMR penalty; uses your step4 similarity)
simdf = pd.read_csv(os.path.join(FINAL, "api_similarity.csv"))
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

# positives per user (internal)
pos_per_user = defaultdict(set)
for _, r in train.iterrows():
    u = m2idx.get(int(r.mashup_id))
    a = a2idx.get(int(r.api_id))
    if u is not None and a is not None:
        pos_per_user[u].add(a)

# ---------- Scoring ----------
def score_user(u_idx):
    # (A,d) @ (d,) -> (A,)
    return torch.mv(I, U[u_idx]).detach().cpu().numpy()

def adjust_scores(base_scores, cand_idx, alpha=1.0, beta=0.5):
    """
    Popularity dampening + TRAIN-tail boost
    base_scores: np.array scores for candidates
    cand_idx:    np.array internal item indices (aligned with base_scores)
    """
    pops  = np.array([pop_raw.get(idx2a[i], 0) for i in cand_idx], dtype=np.float32)
    tails = np.array([1.0 if train_is_tail.get(idx2a[i], False) else 0.0 for i in cand_idx], dtype=np.float32)
    denom = np.power(1.0 + np.log1p(pops), float(alpha))
    return (base_scores / denom) + float(beta) * tails

def mmr(pool_idx, pool_scores, K=10, lam=0.7):
    selected, remaining = [], set(pool_idx.tolist())
    score_map = {int(i): float(s) for i, s in zip(pool_idx, pool_scores)}
    if not remaining: return []
    # start with highest score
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

# ---------- Metrics ----------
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
        if train_is_tail.get(rid, False):
            tail += 1
    return tail / len(pred_items)

# ---------- In-train Leave-One-Out Evaluation ----------
def evaluate_intrain(K=10, alpha=1.0, beta=0.5, lam_mmr=0.7, seed=SEED):
    rng = Random(seed)
    users = [u for u, s in pos_per_user.items() if len(s) >= 2]

    recR, preR, ildR, tailR = [], [], [], []
    recF, preF, ildF, tailF = [], [], [], []

    for u in users:
        pos = sorted(list(pos_per_user[u]))
        hold = rng.choice(pos)
        keep = set(pos); keep.discard(hold)

        base = score_user(u)                 # (A,)
        mask = np.ones(A, dtype=bool)
        if keep: mask[list(keep)] = False
        cand = np.arange(A, dtype=int)[mask]
        if cand.size == 0:
            continue
        base_scores = base[cand]

        # (A) Raw LightGCN
        top_pool = min(TOP_POOL, cand.size)
        idx = np.argpartition(-base_scores, kth=top_pool-1)[:top_pool]
        raw_ranked = cand[idx]
        order = np.argsort(-base_scores[idx])
        raw_ranked = raw_ranked[order]
        raw_pred = raw_ranked[:K].tolist()

        # (B) Tail-Boost + MMR
        adj = adjust_scores(base_scores, cand, alpha=alpha, beta=beta)
        idx2 = np.argpartition(-adj, kth=top_pool-1)[:top_pool]
        pool_c = cand[idx2]
        pool_s = adj[idx2]
        fd_pred = mmr(pool_c, pool_s, K=K, lam=lam_mmr)

        true = [hold]
        recR.append(recall_at_k(true, raw_pred, K));  preR.append(precision_at_k(true, raw_pred, K))
        ildR.append(ild_at_k(raw_pred));               tailR.append(tail_percent(raw_pred))
        recF.append(recall_at_k(true, fd_pred, K));   preF.append(precision_at_k(true, fd_pred, K))
        ildF.append(ild_at_k(fd_pred));               tailF.append(tail_percent(fd_pred))

    def avg(x): return float(np.mean(x)) if len(x) else float("nan")
    print(f"Users evaluated: {len(users)}")
    print(f"[RAW] Recall@{K}: {avg(recR):.4f}  Precision@{K}: {avg(preR):.4f}  ILD@{K}: {avg(ildR):.4f}  Tail%: {avg(tailR)*100:.2f}%")
    print(f"[TB ] Recall@{K}: {avg(recF):.4f}  Precision@{K}: {avg(preF):{'.4f'}}  ILD@{K}: {avg(ildF):.4f}  Tail%: {avg(tailF)*100:.2f}%")

if __name__ == "__main__":
    evaluate_intrain(K=K, alpha=ALPHA, beta=BETA, lam_mmr=LAM_MMR, seed=SEED)
