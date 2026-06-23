"""Configuration for SEERNet.

All settings are plain constants here (there are no command-line arguments);
edit this file to change the network or training configuration.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # --- input / output dimensions -------------------------------------------
    spectrum_channels: int = 94      # 2 proton spectra (trapped, GCR) + 92 heavy-ion species (Z = 1..92)
    spectrum_length: int = 200       # logarithmically spaced energy points per spectrum
    param_dim: int = 9               # equivalent shielding thickness + proton (4) + heavy-ion (4) Weibull parameters
    proton_sigma_points: int = 19    # samples of the proton cross-section curve sigma_p(E)
    heavy_sigma_points: int = 237    # samples of the heavy-ion cross-section curve sigma(L)

    # --- network widths ------------------------------------------------------
    feature_dim: int = 256           # dimension of each encoder output before fusion
    fusion_dim: int = 512            # width of the shared fusion trunk

    # --- loss weights --------------------------------------------------------
    # L_total = L_data + w_weibull * L_weibull + w_let * L_let + w_rate * L_rate
    # L_data  = w_spectrum * (L_shield + L_let_data) + w_sigma * L_sigma + w_rate_data * L_rate_data   (log-scale MSE)
    w_spectrum: float = 1.0          # data term for shielded spectra and LET spectrum
    w_sigma: float = 1.0             # data term for the cross-section curves
    w_rate_data: float = 1.0         # data term for the four SEE rates
    w_weibull: float = 1.0           # operator-consistency: Weibull cross-section parameterization
    w_let: float = 1.0               # operator-consistency: energy -> LET variable transformation
    w_rate: float = 1.0              # operator-consistency: rate convolution integral

    # --- training (cf. Table 3) ----------------------------------------------
    epochs: int = 500
    batch_size: int = 64
    learning_rate: float = 1.0e-3
    weight_decay: float = 0.0
    val_fraction: float = 0.2        # 6 : 2 : 2 train / validation / test split
    test_fraction: float = 0.2
    seed: int = 42
    eps: float = 1.0e-30             # numerical floor for log-scale quantities
