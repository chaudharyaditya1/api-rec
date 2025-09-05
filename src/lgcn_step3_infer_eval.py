import os, json, math
import numpy as np
import pandas as pd
import torch
from collections import defaultdict

FINAL = "data_final"
ART   = "data_ready/lgcn_artifacts"

# ---------- load artifacts ----------
U = torch.load(os.path.join(ART, "user_emb.pt"))      # (M, d)
I = torch.load(os.path.join(ART, "item_emb.pt"))      # (A, d)
with open(os.path.join(ART, "maps.json"), "r") as f:
    maps = json.load(f)
M, A = maps["M"], maps["A"]

mashup_list = np.load(os.path.join(ART, "mashup_list.npy"))
api_list    = np.load(os.path.join(ART, "api_list.npy"))

with open(os.path.join(ART, "pos_per_user.json"), "r") as f:
    pos_per_user = {int(k): set(v) for k, v in json.load(f).items()}

# data for eval
train = pd.read_csv(os.path.join(FINAL, "train_edges.csv"))
val   = pd.read_csv(os.path.join(FINAL, "val_edges.csv"))
test  = pd.read_csv(os.path.join(FINAL, "test_edges.csv"))
popdf = pd.read_csv(os.path.join(FINAL, "api_popularity.csv"))  # api_id, pop_raw, pop_log, pop_bin,...
simdf = pd.read_csv(os.path.join(FINAL, "api_similarity.csv"))  # api_id1, api_id2, sim_score

# maps original ids -> contiguous indices (based on TRAIN)
m2idx = {int(m): i for i, m in enumerate(mashup_list.tolist())}
a2idx = {int(a): i for i, a in enumerate(api_list.tolist())}
idx2a = {i: int(a) for i, a in enumerate(api_list.tolist())}

# popularity dict (only for APIs present in TRAIN side)
pop_raw = {int(r.api_id): int(r.pop_raw) if not np.isnan(r.pop_raw) else 0 for _, r in popdf.iterrows()}

# build API-API similarity dict for fast lookup (internal indices)
# sim is symmetric; we’ll store max(sim(i,j), sim(j,i)) notionally
sim_neighbors = defaultdict(dict)
for _, r in simdf.iterrows():
    a1, a2, s = int(r.api_id1), int(r.api_id2), float(r.sim_score)
    if a1 in a2idx and a2 in a2idx:
        i = a2idx[a1]; j = a2idx[a2]
        sim_neighbors[i][j] = s
        sim_neighbors[j][i] = s

# helper: get similarity in [0,1]
def api_sim(i, j):
    if i == j: return 1.0
    return sim_neighbors[i].get(j, 0.0)

# ---------- scoring ----------
U = U.float(); I = I.float()
I_T = I.t().contiguous()

def score_user(u_idx):
    # dot(U[u], I[:])
    return torch.mv(I_T, U[u_idx])   # (A,)

# ---------- popularity dampening ----------
def dampen_scores(scores_np, lambda_pop=1.0):
    # scores' = scores / (1 + log(1 + pop_raw))
    # vectorize on common set; missing pop -> 0
    pops = np.array([pop_raw.get(idx2a[i], 0) for i in range(A)], dtype=np.float32)
    denom = 1.0 + np.log1p(pops) * lambda_pop
    return scores_np / denom

# ---------- MMR diversity re-ranking ----------
def mmr_rerank(candidate_indices, base_scores, K=10, lam=0.7):
    # candidate_indices: np.array of api_idx (internal)
    # base_scores: np.array of same length (already dampened)
    selected = []
    remaining = set(candidate_indices.tolist())

    # pre-map score
    score_map = {int(i): float(s) for i, s in zip(candidate_indices, base_scores)}

    # start with highest score
    if not remaining: return []
    first = int(max(remaining, key=lambda x: score_map[x]))
    selected.append(first)
    remaining.remove(first)

    while len(selected) < K and remaining:
        best_j = None
        best_val = -1e9
        for j in list(remaining):
            # similarity to already selected = max sim
            max_sim = 0.0
            for i in selected:
                max_sim = max(max_sim, api_sim(i, j))
            # MMR: lam * relevance - (1-lam) * max_sim
            val = lam * score_map[j] - (1.0 - lam) * max_sim
            if val > best_val:
                best_val = val
                best_j = j
        if best_j is None:
            break
        selected.append(int(best_j))
        remaining.remove(best_j)
    return selected

# ---------- evaluation metrics ----------
def recall_at_k(true_items, pred_items, k):
    if not true_items: return 0.0
    return len(set(true_items) & set(pred_items[:k])) / len(set(true_items))

def precision_at_k(true_items, pred_items, k):
    if k == 0: return 0.0
    return len(set(true_items) & set(pred_items[:k])) / float(k)

def ild_at_k(pred_items):
    # Intra-List Diversity = average(1 - sim(i,j)) over all i<j
    if len(pred_items) < 2: return 0.0
    sims = []
    for i in range(len(pred_items)):
        for j in range(i+1, len(pred_items)):
            sims.append(api_sim(pred_items[i], pred_items[j]))
    sims = np.array(sims, dtype=np.float32)
    return float(np.mean(1.0 - sims)) if sims.size > 0 else 0.0

def long_tail_coverage(pred_items):
    # % of recommended APIs that are in "tail" bin
    tail = 0; total = len(pred_items)
    if total == 0: return 0.0
    for api_idx in pred_items:
        api_id_real = idx2a[int(api_idx)]
        # if not found in popdf, treat as tail
        row = popdf.loc[popdf["api_id"] == api_id_real]
        if row.empty:
            tail += 1
        else:
            pb = str(row.iloc[0]["pop_bin"])
            if pb == "tail" or pb == "nan": tail += 1
    return tail / total

# ---------- recommend for one user ----------
def recommend_for_user(u_real, K=10, lambda_pop=1.0, lam_mmr=0.7):
    if u_real not in m2idx:
        return []  # user not in train
    u_idx = m2idx[u_real]
    # base scores
    scores = score_user(u_idx).detach().cpu().numpy()
    # remove already-used TRAIN positives (recommend new)
    used = pos_per_user.get(u_idx, set())
    mask = np.ones(A, dtype=bool)
    if used:
        mask[list(used)] = False
    candidates = np.arange(A, dtype=int)[mask]
    if candidates.size == 0:
        return []
    cand_scores = scores[candidates]
    # popularity dampening
    cand_scores = dampen_scores(cand_scores, lambda_pop=lambda_pop)
    # get top pool (e.g., 200) before MMR to speed
    top_pool = min(200, len(candidates))
    top_idx = np.argpartition(-cand_scores, kth=top_pool-1)[:top_pool]
    pool_cands = candidates[top_idx]
    pool_scores = cand_scores[top_idx]
    # MMR re-rank
    reranked = mmr_rerank(pool_cands, pool_scores, K=K, lam=lam_mmr)
    return reranked  # list of api_idx (internal)

# ---------- full evaluation on TEST ----------
def evaluate(K=10, lambda_pop=1.0, lam_mmr=0.7):
    grouped = test.groupby("mashup_id")["api_id"].apply(list)
    recs = 0
    recalls, precisions, ilds, tails = [], [], [], []

    for u_real, true_list in grouped.items():
        # keep only true APIs that also exist on TRAIN item side
        true_int = [a2idx[x] for x in true_list if x in a2idx]
        if len(true_int) == 0:
            continue
        pred_int = recommend_for_user(u_real, K=K, lambda_pop=lambda_pop, lam_mmr=lam_mmr)
        if len(pred_int) == 0:
            continue
        recalls.append(recall_at_k(true_int, pred_int, K))
        precisions.append(precision_at_k(true_int, pred_int, K))
        ilds.append(ild_at_k(pred_int))
        tails.append(long_tail_coverage(pred_int))
        recs += 1

    print(f"Users evaluated: {recs}")
    print(f"Recall@{K}:    {np.mean(recalls):.4f}")
    print(f"Precision@{K}: {np.mean(precisions):.4f}")
    print(f"ILD@{K}:       {np.mean(ilds):.4f}  (higher = more diverse)")
    print(f"Tail% @ {K}:   {np.mean(tails)*100:.2f}% (long-tail coverage)")

if __name__ == "__main__":
    # You can tune lambda_pop (bias control) and lam_mmr (diversity weight)
    # lambda_pop: 0.0 = off, 1.0 = default, 2.0 = stronger dampening
    # lam_mmr:   1.0 = pure relevance, 0.5 = more diversity
    evaluate(K=10, lambda_pop=1.0, lam_mmr=0.7)
