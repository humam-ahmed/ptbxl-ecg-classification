import argparse

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import CLASSES, ROOT, PTBXLDataset, load_data
from src.model import ECGCNN
from src.train import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", type=int, nargs="+", default=[16, 64, 128])
    parser.add_argument("--name", default="final")
    args = parser.parse_args()

    data = load_data()
    test_loader = DataLoader(PTBXLDataset(*data["test"]), batch_size=64, shuffle=False)

    model = ECGCNN(channels=tuple(args.channels))
    model.load_state_dict(torch.load(ROOT / "data" / f"best_{args.name}.pt"))

    loss, aucs, probs, true = evaluate(model, test_loader, nn.BCEWithLogitsLoss())

    print(f"TEST loss {loss:.3f} | mean AUROC {aucs.mean():.4f}")
    for c, a in zip(CLASSES, aucs):
        print(f"  {c}: {a:.3f}")

    meta = data["meta_test"]
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    np.savez(
        out / f"test_predictions_{args.name}.npz",
        probs=probs,
        true=true,
        age=meta["age"].values,
        age_clean=meta["age_clean"].values,
        sex=meta["sex"].values,
    )
    print("saved predictions for the subgroup and calibration analysis")


if __name__ == "__main__":
    main()