import os
import pandas as pd
import numpy as np

FINAL = "data_final"
OUT = "data_ready/lgcn_artifacts"

os.makedirs(OUT, exist_ok=True)

train = pd.read_csv(os.path.join(FINAL, "train_edges.csv"))

# popularity inside TRAIN (only those APIs that occur in train)
pop = train.groupby("api_id")["mashup_id"].nunique().reset_index()
pop = pop.rename(columns={"mashup_id":"pop_train"})

# define relative bins inside TRAIN set
# you can tweak thresholds:
# - head: top 20% by pop
# - torso: next 30%
# - tail: bottom 50%
q80 = pop["pop_train"].quantile(0.80)
q50 = pop["pop_train"].quantile(0.50)

def label_row(v):
    if v >= q80:
        return "head"
    elif v >= q50:
        return "torso"
    else:
        return "tail"

pop["pop_bin_train"] = pop["pop_train"].apply(label_row)
pop.to_csv(os.path.join(OUT, "api_popularity_train_bins.csv"), index=False)

print(pop["pop_bin_train"].value_counts(dropna=False))
print("Saved:", os.path.join(OUT, "api_popularity_train_bins.csv"))
