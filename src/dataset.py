import ast
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent.parent   # the "Extra Project" folder
PTBXL = ROOT / "data" / "ptb_xl"
CACHE = ROOT / "data" / "signals_100hz.npy"
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


def load_data():
    df = pd.read_csv(PTBXL / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

    scp = pd.read_csv(PTBXL / "scp_statements.csv", index_col=0)
    scp = scp[scp["diagnostic"] == 1]
    df["superclasses"] = df["scp_codes"].apply(
        lambda codes: sorted({scp.loc[c, "diagnostic_class"] for c in codes if c in scp.index})
    )
    df["age_clean"] = df["age"].where(df["age"] < 300)

    Y = np.stack(
        [df["superclasses"].apply(lambda s: c in s).astype(int).values for c in CLASSES], axis=1
    ).astype(np.float32)

    if CACHE.exists():
        X = np.load(CACHE)
    else:
        X = np.stack([wfdb.rdsamp(str(PTBXL / f))[0] for f in df["filename_lr"]]).astype(np.float32)
        np.save(CACHE, X)

    labelled = Y.sum(axis=1) > 0
    fold = df["strat_fold"].values
    train = (fold <= 8) & labelled
    val = (fold == 9) & labelled
    test = (fold == 10) & labelled

    mean = X[train].mean(axis=(0, 1))     # training folds only
    std = X[train].std(axis=(0, 1))
    X = (X - mean) / std

    return {
        "train": (X[train], Y[train]),
        "val": (X[val], Y[val]),
        "test": (X[test], Y[test]),
        "meta_test": df[test],            # age/sex of the test ECGs, for Stage 2
    }


class PTBXLDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.from_numpy(X).permute(0, 2, 1).contiguous()
        self.Y = torch.from_numpy(Y)

    def __len__(self):
        return len(self.Y)

    def __getitem__(self, i):
        return self.X[i], self.Y[i]