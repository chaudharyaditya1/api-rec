import os, json, math, random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ART = "data_ready/lgcn_artifacts"
os.makedirs(ART, exist_ok=True)

# ---------------------------
# Utils: load artifacts
# ---------------------------
norm_adj = torch.load(os.path.join(ART, "norm_adj.pt"))  # sparse (N x N)
with open(os.path.join(ART, "maps.json"), "r") as f:
    maps = json.load(f)
M, A = maps["M"], maps["A"]
N = M + A

with open(os.path.join(ART, "pos_per_user.json"), "r") as f:
    pos_per_user = {int(k): set(v) for k, v in json.load(f).items()}

device = torch.device("cpu")  # CPU training

# ---------------------------
# LightGCN model (FIXED: no @torch.no_grad on forward)
# ---------------------------
class LightGCN(nn.Module):
    def __init__(self, num_users, num_items, embed_dim=64, num_layers=3):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embed_dim = embed_dim
        self.num_layers = num_layers

        # user+item embeddings as one table
        self.E = nn.Embedding(num_users + num_items, embed_dim)
        nn.init.xavier_uniform_(self.E.weight)

    def forward(self, norm_adj):
        """propagate K layers and average (LightGCN)"""
        all_embs = [self.E.weight]                      # (N x d) requires_grad=True
        x = self.E.weight
        for _ in range(self.num_layers):
            x = torch.sparse.mm(norm_adj, x)           # keeps grad wrt self.E.weight
            all_embs.append(x)
        out = torch.stack(all_embs, dim=0).mean(dim=0) # (N x d)
        return out

    def get_user_item(self, norm_adj):
        Z = self.forward(norm_adj)
        U = Z[:self.num_users]
        I = Z[self.num_users:]
        return U, I

# ---------------------------
# BPR Loss
# ---------------------------
def bpr_loss(u_emb, pos_emb, neg_emb, reg=1e-4):
    pos_scores = torch.sum(u_emb * pos_emb, dim=1)
    neg_scores = torch.sum(u_emb * neg_emb, dim=1)
    diff = pos_scores - neg_scores
    loss = -torch.log(torch.sigmoid(diff) + 1e-12).mean()
    l2 = (u_emb.norm(2, dim=1).pow(2).mean() +
          pos_emb.norm(2, dim=1).pow(2).mean() +
          neg_emb.norm(2, dim=1).pow(2).mean())
    return loss + reg * l2

# ---------------------------
# Sampler
# ---------------------------
users_with_pos = [u for u in range(M) if len(pos_per_user[u]) > 0]

def sample_batch(batch_size=1024):
    batch_u, batch_p, batch_n = [], [], []
    for _ in range(batch_size):
        u = random.choice(users_with_pos)
        p = random.choice(tuple(pos_per_user[u]))
        # negative item
        while True:
            n = random.randrange(A)
            if n not in pos_per_user[u]:
                break
        batch_u.append(u); batch_p.append(p); batch_n.append(n)
    return (torch.tensor(batch_u, dtype=torch.long),
            torch.tensor(batch_p, dtype=torch.long),
            torch.tensor(batch_n, dtype=torch.long))

# ---------------------------
# Train
# ---------------------------
def train_lgcn(epochs=15, lr=1e-3, batch_size=2048, embed_dim=64, num_layers=3, reg=1e-4, log_every=50):
    model = LightGCN(M, A, embed_dim=embed_dim, num_layers=num_layers)
    model.train()
    opt = optim.Adam(model.parameters(), lr=lr)

    NA = norm_adj.coalesce()  # sparse adj

    steps_per_epoch = max(1, (len(users_with_pos) * 5) // batch_size)
    global_step = 0

    for ep in range(1, epochs + 1):
        epoch_loss = 0.0
        for _ in range(steps_per_epoch):
            u, p, n = sample_batch(batch_size)

            Z = model(NA)  # (N x d), keeps grad
            U = Z[:M]
            I = Z[M:]

            u_emb = U[u]
            p_emb = I[p]
            n_emb = I[n]

            loss = bpr_loss(u_emb, p_emb, n_emb, reg=reg)
            opt.zero_grad()
            loss.backward()
            opt.step()

            epoch_loss += loss.item()
            global_step += 1

            if global_step % log_every == 0:
                print(f"[ep {ep}] step {global_step} loss={loss.item():.4f}")

        print(f"Epoch {ep}/{epochs} avg_loss={epoch_loss/steps_per_epoch:.4f}")

    # final embeddings (no grad needed for saving)
    model.eval()
    with torch.no_grad():
        Z = model(NA)
        U = Z[:M].cpu()
        I = Z[M:].cpu()

    torch.save(U, os.path.join(ART, "user_emb.pt"))
    torch.save(I, os.path.join(ART, "item_emb.pt"))
    with open(os.path.join(ART, "train_config.json"), "w") as f:
        json.dump({
            "epochs": epochs, "lr": lr, "batch_size": batch_size,
            "embed_dim": embed_dim, "num_layers": num_layers, "reg": reg
        }, f)
    print("Saved embeddings to user_emb.pt / item_emb.pt")

if __name__ == "__main__":
    train_lgcn(
        epochs=15,         # you can bump to 20–25 later
        lr=1e-3,
        batch_size=2048,   # reduce to 1024 if RAM high
        embed_dim=64,
        num_layers=3,
        reg=1e-4,
        log_every=50
    )
