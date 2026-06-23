"""Train SEERNet.

Usage:
    python train.py            # reads the dataset from ./dataset and writes seernet.pt

All settings live in config.py (there are no command-line arguments). The
dataset directory is expected to contain RUN_* sample folders as described in
data.py.
"""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader, random_split

from config import Config
from data import SEEDataset, collate
from losses import SEERNetLoss
from model import SEERNet

DATASET_DIR = "dataset"
CHECKPOINT = "seernet.pt"


def _run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total = 0.0
    for batch in loader:
        spectra = batch["spectra"].to(device)
        params = batch["params"].to(device)
        targets = {k: v.to(device) for k, v in batch["targets"].items()}
        with torch.set_grad_enabled(train):
            loss, _ = criterion(model(spectra, params), targets, params)
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total += float(loss.detach())
    return total / max(len(loader), 1)


def main():
    cfg = Config()
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = SEEDataset(DATASET_DIR, spectrum_length=cfg.spectrum_length)
    n = len(dataset)
    n_test = int(cfg.test_fraction * n)
    n_val = int(cfg.val_fraction * n)
    generator = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set, _ = random_split(dataset, [n - n_val - n_test, n_val, n_test], generator=generator)

    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_set, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate)

    model = SEERNet(cfg).to(device)
    criterion = SEERNetLoss(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    best_val = float("inf")
    for epoch in range(1, cfg.epochs + 1):
        train_loss = _run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss = _run_epoch(model, val_loader, criterion, device)
        print(f"epoch {epoch:3d}/{cfg.epochs}  train {train_loss:.4f}  val {val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), CHECKPOINT)
    print(f"done; best validation loss {best_val:.4f}; model saved to {CHECKPOINT}")


if __name__ == "__main__":
    main()
