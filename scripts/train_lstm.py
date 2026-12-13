import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import FEATURE_DIM, EMBEDDING_DIM, HIDDEN_DIM, LSTM_LAYERS, MODELS_DIR
from core.dataset import GaitDataset, collate_fn
from core.gait_model import GaitLSTM


def evaluate(model, loader, device):
    model.eval()
    total = correct = 0
    with torch.no_grad():
        for x, y, lengths in loader:
            x, y = x.to(device), y.to(device)
            _, logits = model(x)
            preds = logits.argmax(dim=1)
            correct += int((preds == y).sum().item())
            total += int(y.numel())
    return correct / max(1, total)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/gait_sequences_54_train.npz")
    parser.add_argument("--val", default="data/gait_sequences_54_val.npz")
    parser.add_argument("--out", default=str(MODELS_DIR / "gait_lstm_18_classifier.pth"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--pooling", default="mean", choices=["last", "mean", "meanstd"])
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    train_path = Path(args.train)
    val_path = Path(args.val)
    if not train_path.is_absolute():
        train_path = root / train_path
    if not val_path.is_absolute():
        val_path = root / val_path
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    train_ds = GaitDataset(train_path)
    label_map = train_ds.label_map
    val_ds = GaitDataset(val_path, label_map=label_map)
    print("classes:", len(label_map), label_map)
    print("train:", len(train_ds), "val:", len(val_ds))

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, collate_fn=collate_fn)

    device = torch.device("cpu")
    model = GaitLSTM(
        input_dim=FEATURE_DIM, hidden_dim=HIDDEN_DIM, emb_dim=EMBEDDING_DIM,
        num_layers=LSTM_LAYERS, num_classes=len(label_map), pooling=args.pooling,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_acc = -1.0
    best_epoch = 0
    no_improve = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = correct = total = 0
        for x, y, lengths in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            _, logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * x.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == y).sum().item())
            total += int(y.numel())
        train_acc = correct / max(1, total)
        val_acc = evaluate(model, val_loader, device) if len(val_ds) else 0.0
        print(f"epoch {epoch:02d}: loss={total_loss/max(1,total):.4f} train_acc={train_acc:.3f} val_acc={val_acc:.3f}")
        if val_acc > best_acc + 1e-6:
            best_acc = val_acc
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), out_path)
            print("  saved best:", out_path)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print("early stop")
                break

    if best_epoch == 0:
        torch.save(model.state_dict(), out_path)
    print(f"best_epoch={best_epoch}, best_val_acc={best_acc:.3f}, model={out_path}")


if __name__ == "__main__":
    main()


