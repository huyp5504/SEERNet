"""Dataset reader for SEERNet.

Each sample is a directory ``RUN_*`` produced by the reference SEE simulation
workflow, with two sub-folders:

  INPUT/   device and shielding settings
           HIShieldInput.txt      -> equivalent shielding thickness
           FitProtonInput.txt     -> proton  Weibull parameters
           FitHeavyIonInput.txt   -> heavy-ion Weibull parameters
  OUTPUT/  simulator results
           FLUXPT, FLUXPC, FLUX1..FLUX92      incident differential spectra (model inputs)
           SFLUXPT, SFLUXPC, SFLUX1..SFLUX92  shielded spectra              (labels)
           SLET, SIGMAPO, SIGMAHIO, SEERATE   LET spectrum, cross sections, SEE rates (labels)
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

_NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[Ee][-+]?\d+)?")


def _read_numbers(path: Path) -> list[float]:
    out: list[float] = []
    for line in path.read_text(errors="ignore").splitlines():
        out.extend(float(m.group(0)) for m in _NUMBER.finditer(line))
    return out


def _read_two_column(path: Path) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for line in path.read_text(errors="ignore").splitlines():
        parts = [p for p in re.split(r"[\s,]+", line.strip()) if p]
        if len(parts) < 2:
            continue
        try:
            xs.append(float(parts[0]))
            ys.append(float(parts[1]))
        except ValueError:
            continue
    return np.asarray(xs, np.float32), np.asarray(ys, np.float32)


def _resample(values: np.ndarray, length: int) -> np.ndarray:
    values = np.asarray(values, np.float32)
    if values.shape[0] == length:
        return values
    src = np.linspace(0.0, 1.0, values.shape[0], dtype=np.float32)
    dst = np.linspace(0.0, 1.0, length, dtype=np.float32)
    return np.interp(dst, src, values).astype(np.float32)


def normalize_params(p: np.ndarray) -> np.ndarray:
    """Scale the nine physical parameters into a comparable numerical range.
    Saturation cross sections (indices 3 and 7) are log10-scaled; the others
    are divided by their nominal upper bound."""
    p = p.astype(np.float32).copy()
    p[0] /= 20.0                                       # thickness (mm Al)
    p[1] /= 400.0                                      # proton threshold
    p[2] /= 400.0                                      # proton width
    p[3] = (np.log10(max(p[3], 1e-30)) + 30.0) / 30.0  # proton saturation cross section
    p[4] /= 30.0                                       # proton slope
    p[5] /= 100.0                                      # heavy-ion threshold
    p[6] /= 100.0                                      # heavy-ion width
    p[7] = (np.log10(max(p[7], 1e-30)) + 30.0) / 30.0  # heavy-ion saturation cross section
    p[8] /= 30.0                                       # heavy-ion slope
    return p


class SEEDataset(Dataset):
    def __init__(self, root: str, spectrum_length: int = 200):
        self.root = Path(root)
        self.length = spectrum_length
        self.runs = sorted(
            [d for d in self.root.glob("RUN_*") if (d / "INPUT").exists() and (d / "OUTPUT").exists()],
            key=lambda d: int(d.name.split("_")[1]),
        )
        if not self.runs:
            raise ValueError(f"no RUN_* samples found in {self.root}")

    def __len__(self) -> int:
        return len(self.runs)

    def __getitem__(self, index: int) -> dict:
        run = self.runs[index]
        out = run / "OUTPUT"
        incident = [self._spectrum(out / "FLUXPT.txt"), self._spectrum(out / "FLUXPC.txt")]
        incident += [self._spectrum(out / f"FLUX{i}.txt") for i in range(1, 93)]
        shield = [self._spectrum(out / "SFLUXPT.txt"), self._spectrum(out / "SFLUXPC.txt")]
        shield += [self._spectrum(out / f"SFLUX{i}.txt") for i in range(1, 93)]
        _, let = _read_two_column(out / "SLET.txt")
        _, sigma_p = _read_two_column(out / "SIGMAPO.txt")
        _, sigma_h = _read_two_column(out / "SIGMAHIO.txt")
        rates = np.asarray(_read_numbers(out / "SEERATE.txt")[-4:], np.float32)

        spectra = np.log10(np.maximum(np.stack(incident, axis=0), 1e-30)).astype(np.float32)
        return {
            "spectra": torch.from_numpy(spectra),
            "params": torch.from_numpy(normalize_params(self._params(run / "INPUT"))),
            "targets": {
                "shield_spectra": torch.from_numpy(np.stack(shield, axis=0).astype(np.float32)),
                "let_spectrum": torch.from_numpy(_resample(let, self.length)),
                "sigma_proton": torch.from_numpy(sigma_p.astype(np.float32)),
                "sigma_heavy_ion": torch.from_numpy(sigma_h.astype(np.float32)),
                "rates": torch.from_numpy(rates),
            },
        }

    def _spectrum(self, path: Path) -> np.ndarray:
        _, values = _read_two_column(path)
        return _resample(values, self.length)

    def _params(self, input_dir: Path) -> np.ndarray:
        thickness = _read_numbers(input_dir / "HIShieldInput.txt")[-1]
        proton = _read_numbers(input_dir / "FitProtonInput.txt")[-4:]
        heavy = _read_numbers(input_dir / "FitHeavyIonInput.txt")[-4:]
        return np.asarray([thickness, *proton, *heavy], np.float32)


def collate(batch: list[dict]) -> dict:
    keys = batch[0]["targets"].keys()
    return {
        "spectra": torch.stack([b["spectra"] for b in batch]),
        "params": torch.stack([b["params"] for b in batch]),
        "targets": {k: torch.stack([b["targets"][k] for b in batch]) for k in keys},
    }
