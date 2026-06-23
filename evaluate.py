"""Evaluate a trained SEERNet checkpoint on the held-out test split.

Usage:
    python evaluate.py         # reads ./dataset and ./seernet.pt

Reports, for each SEE rate (cosmic-ray proton, trapped proton, heavy ion,
total), the logarithmic RMSE and the coefficient of determination R^2 between
the predicted and the reference (simulator) rates.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from config import Config
from data import SEEDataset, collate
from model import SEERNet

DATASET_DIR = "dataset"
CHECKPOINT = "seernet.pt"
RATE_NAMES = ["cosmic_proton", "trapped_proton", "heavy_ion", "total"]


def main():
    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = SEEDataset(DATASET_DIR, spectrum_length=cfg.spectrum_length)
    n = len(dataset)
    n_test = int(cfg.test_fraction * n)
    n_val = int(cfg.val_fraction * n)
    generator = torch.Generator().manual_seed(cfg.seed)
    _, _, test_set = random_split(dataset, [n - n_val - n_test, n_val, n_test], generator=generator)
    loader = DataLoader(test_set, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate)

    model = SEERNet(cfg).to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()

    preds, trues = [], []
    with torch.no_grad():
        for batch in loader:
            outputs = model(batch["spectra"].to(device), batch["params"].to(device))
            preds.append(torch.pow(10.0, outputs["rates"].clamp(-30.0, 30.0)).cpu())
            trues.append(batch["targets"]["rates"])
    pred = torch.cat(preds).numpy()
    true = torch.cat(trues).numpy()

    eps = cfg.eps
    print(f"{'rate':16s} {'log10_RMSE':>11s} {'R2':>8s}")
    for i, name in enumerate(RATE_NAMES):
        p = np.clip(pred[:, i], eps, None)
        t = np.clip(true[:, i], eps, None)
        log_rmse = float(np.sqrt(np.mean((np.log10(p) - np.log10(t)) ** 2)))
        r2 = float(1.0 - np.sum((p - t) ** 2) / (np.sum((t - t.mean()) ** 2) + eps))
        print(f"{name:16s} {log_rmse:11.4f} {r2:8.4f}")


if __name__ == "__main__":
    main()
