"""Train one model on one dataset with the final configuration from the experiments.

    python -m src.train --model resnet18 --dataset moles
"""
import argparse
import os

import torch
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, SequentialLR
from tqdm import tqdm

from src.data import NUM_CLASSES, SIZE, make_loaders, make_weighted_criterion
from src.models import CNN, MLP, make_resnet18

# Final configuration per (model, dataset). The weighted sampler on faces
# destabilised training, so faces use the class-weighted loss only.
CONFIGS = {
    ("mlp", "moles"): dict(epochs=50, lr=3e-4, batch_size=64, sampler=True, dropout=0.4),
    ("mlp", "faces"): dict(epochs=50, lr=3e-4, batch_size=64, sampler=True, dropout=0.4),
    ("cnn", "moles"): dict(epochs=60, lr=3e-4, batch_size=64, sampler=True, dropout=0.4, kernel=5),
    ("cnn", "faces"): dict(epochs=60, lr=1e-4, batch_size=64, sampler=False, dropout=0.3, kernel=3),
    ("resnet18", "moles"): dict(epochs=30, batch_size=32, sampler=True),
    ("resnet18", "faces"): dict(epochs=30, batch_size=32, sampler=False),
}
FROZEN_EPOCHS, WARMUP_EPOCHS = 5, 3


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = correct = total = 0
    for x, y in tqdm(loader, leave=False, desc="train"):
        x, y = x.float().to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, preds, labels = 0.0, [], []
    for x, y in tqdm(loader, leave=False, desc="eval "):
        x, y = x.float().to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * len(y)
        preds += logits.argmax(1).tolist()
        labels += y.tolist()
    return total_loss / len(labels), preds, labels


def fit(model, train_loader, val_loader, epochs, criterion, optimizer, scheduler, device, tag):
    """Train for `epochs`, then restore the weights with the lowest validation loss."""
    best_loss, best_state = float("inf"), None
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, preds, labels = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        if va_loss < best_loss:
            best_loss, best_state = va_loss, {k: v.clone() for k, v in model.state_dict().items()}
        print(f"[{tag}] {epoch:02d}/{epochs} | train {tr_loss:.4f}/{tr_acc:.3f} | "
              f"val {va_loss:.4f}/{accuracy_score(labels, preds):.3f}")
    model.load_state_dict(best_state)


def warmup_cosine(optimizer, warmup_epochs, total_epochs):
    """Linear LR warmup, then cosine decay to zero."""
    warmup_epochs = min(warmup_epochs, total_epochs)
    return SequentialLR(optimizer, milestones=[warmup_epochs], schedulers=[
        LambdaLR(optimizer, lambda e: (e + 1) / warmup_epochs),
        CosineAnnealingLR(optimizer, T_max=max(1, total_epochs - warmup_epochs)),
    ])


def train_resnet(cfg, train_loader, val_loader, criterion, device, pretrained):
    """Phase 1: train only the new head. Phase 2: fine-tune everything with a lower backbone LR."""
    frozen = min(FROZEN_EPOCHS, cfg["epochs"] - 1)
    model = make_resnet18(NUM_CLASSES, freeze_backbone=True, pretrained=pretrained).to(device)
    opt = optim.Adam(model.fc.parameters(), lr=1e-3, weight_decay=1e-4)
    fit(model, train_loader, val_loader, frozen, criterion, opt, warmup_cosine(opt, WARMUP_EPOCHS, frozen),
        device, "resnet18-frozen")

    for p in model.parameters():
        p.requires_grad = True
    rest = cfg["epochs"] - frozen
    backbone = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    opt = optim.Adam([{"params": backbone, "lr": 1e-4}, {"params": model.fc.parameters(), "lr": 1e-3}],
                     weight_decay=1e-4)
    fit(model, train_loader, val_loader, rest, criterion, opt, warmup_cosine(opt, WARMUP_EPOCHS, rest),
        device, "resnet18-full")
    return model


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["mlp", "cnn", "resnet18"])
    ap.add_argument("--dataset", required=True, choices=["moles", "faces"])
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--epochs", type=int, help="override the configured number of epochs")
    ap.add_argument("--batch-size", type=int, help="override the configured batch size")
    ap.add_argument("--no-pretrained", action="store_true", help="random-init ResNet (used by the smoke test)")
    args = ap.parse_args(argv)

    cfg = dict(CONFIGS[(args.model, args.dataset)])
    cfg["epochs"] = args.epochs or cfg["epochs"]
    cfg["batch_size"] = args.batch_size or cfg["batch_size"]
    if args.model == "resnet18" and cfg["epochs"] < 2:
        ap.error("resnet18 needs at least 2 epochs (frozen phase + fine-tuning phase)")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds, train_loader, val_loader = make_loaders(args.model, args.dataset, args.data_root,
                                                      cfg["batch_size"], cfg["sampler"])
    criterion = make_weighted_criterion(train_ds.labels(), device)

    if args.model == "resnet18":
        model = train_resnet(cfg, train_loader, val_loader, criterion, device, not args.no_pretrained)
    else:
        if args.model == "mlp":
            model = MLP(3 * SIZE["mlp"] ** 2, NUM_CLASSES, cfg["dropout"])
        else:
            model = CNN(NUM_CLASSES, cfg["kernel"], cfg["dropout"])
        model = model.to(device)
        opt = optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
        fit(model, train_loader, val_loader, cfg["epochs"], criterion, opt,
            CosineAnnealingLR(opt, T_max=cfg["epochs"]), device, args.model)

    _, preds, labels = evaluate(model, val_loader, criterion, device)
    acc, f1 = accuracy_score(labels, preds), f1_score(labels, preds, average="macro", zero_division=0)
    print(f"{args.model} / {args.dataset}: accuracy {acc:.4f} | macro-F1 {f1:.4f}")

    os.makedirs(args.out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.out_dir, f"{args.dataset}_{args.model}.pt"))
    return acc, f1


if __name__ == "__main__":
    main()
