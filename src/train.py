import argparse

import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import ROOT, PTBXLDataset, load_data
from src.model import ECGCNN


def train_one_epoch(model, loader, loss_fn, optimizer):
    model.train()
    total = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(yb)
    return total / len(loader.dataset)


def evaluate(model, loader, loss_fn):
    model.eval()
    total, all_probs, all_true = 0.0, [], []
    with torch.no_grad():
        for xb, yb in loader:
            out = model(xb)
            total += loss_fn(out, yb).item() * len(yb)
            all_probs.append(torch.sigmoid(out))
            all_true.append(yb)
    probs = torch.cat(all_probs).numpy()
    true = torch.cat(all_true).numpy()
    aucs = roc_auc_score(true, probs, average=None)
    return total / len(loader.dataset), aucs, probs, true


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", type=int, nargs="+", default=[16, 64])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--name", default="small")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    data = load_data()
    train_loader = DataLoader(PTBXLDataset(*data["train"]), batch_size=64, shuffle=True)
    val_loader = DataLoader(PTBXLDataset(*data["val"]), batch_size=64, shuffle=False)

    model = ECGCNN(channels=tuple(args.channels))
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best = 0.0
    ckpt = ROOT / "data" / f"best_{args.name}.pt"
    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        va_loss, aucs, _, _ = evaluate(model, val_loader, loss_fn)
        print(f"epoch {epoch}: train {tr_loss:.3f} | val {va_loss:.3f} | "
              f"AUROC {aucs.round(3)} | mean {aucs.mean():.3f}")
        if aucs.mean() > best:
            best = aucs.mean()
            torch.save(model.state_dict(), ckpt)

    print(f"best validation mean AUROC: {best:.4f} ({args.name}, channels={args.channels})")


if __name__ == "__main__":
    main()