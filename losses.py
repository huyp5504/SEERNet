"""Physics-constrained loss for SEERNet.

    L_total = L_data + w_weibull * L_weibull + w_let * L_let + w_rate * L_rate

* L_data    : weighted log-scale MSE between the network outputs and the
              simulator labels (shielded spectra, LET spectrum, cross sections,
              SEE rates).
* L_weibull : the predicted cross sections must equal the analytic Weibull
              curve defined by the input device parameters.
* L_let     : the predicted LET spectrum must equal the LET spectrum obtained
              from the predicted shielded heavy-ion spectra by the (flux-
              conserving) energy -> LET variable transformation.
* L_rate    : the predicted SEE rates must equal the convolution of the
              predicted cross sections with the predicted shielded spectra,
              evaluated by a differentiable trapezoidal integration.

All operator-consistency terms use the network's own predictions, so they
penalize internal inconsistency rather than fitting additional labels.
"""
from __future__ import annotations

import torch
from torch import nn

from config import Config


def _target_log(target: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.log10(torch.clamp(target, min=eps))


def _to_physical(pred_log: torch.Tensor) -> torch.Tensor:
    return torch.pow(10.0, torch.clamp(pred_log, min=-30.0, max=30.0))


def _trapz(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.trapezoid(y, x=x.to(y.device, y.dtype), dim=-1)


def _interp_index(source: torch.Tensor, target: torch.Tensor):
    """Pre-compute linear-interpolation indices/weights to resample a quantity
    defined on ``source`` onto ``target`` (both monotonically increasing)."""
    source = source.float().cpu()
    target = target.float().cpu().clamp(min=float(source[0]), max=float(source[-1]))
    right = torch.searchsorted(source, target, right=False).clamp(1, source.numel() - 1)
    left = right - 1
    weight = (target - source[left]) / (source[right] - source[left]).clamp_min(1e-30)
    return left.long(), right.long(), weight.float()


def _interp(values: torch.Tensor, left, right, weight) -> torch.Tensor:
    w = weight.to(values.device, values.dtype)
    lo = values.index_select(-1, left.to(values.device))
    hi = values.index_select(-1, right.to(values.device))
    return lo * (1.0 - w) + hi * w


def _energy_to_let_mapping(energy_grid: torch.Tensor, let_grid: torch.Tensor):
    """Log-linear energy <-> LET correspondence with its Jacobian |dE/dL|,
    used to enforce flux conservation in the LET transformation."""
    eps = 1e-30
    e, l = energy_grid.float().cpu(), let_grid.float().cpu()
    log_e0, log_e_span = torch.log(e[0].clamp_min(eps)), torch.log(e[-1].clamp_min(eps)) - torch.log(e[0].clamp_min(eps))
    log_l0, log_l_span = torch.log(l[0].clamp_min(eps)), torch.log(l[-1].clamp_min(eps)) - torch.log(l[0].clamp_min(eps))
    fraction = (torch.log(l.clamp_min(eps)) - log_l0) / log_l_span.clamp_min(eps)
    target_energy = torch.exp(log_e0 + fraction * log_e_span)
    jacobian = target_energy / l.clamp_min(eps) * (log_e_span / log_l_span.clamp_min(eps))
    return target_energy.float(), jacobian.float()


def _weibull(params: torch.Tensor, grid: torch.Tensor, eps: float) -> torch.Tensor:
    """sigma(x) = sigma_sat * (1 - exp(-((x - L0) / W)^s))  for x > L0."""
    threshold, width = params[:, 0:1], torch.clamp(params[:, 1:2], min=eps)
    sigma_sat, slope = torch.clamp(params[:, 2:3], min=eps), torch.clamp(params[:, 3:4], min=eps)
    active = torch.clamp((grid.unsqueeze(0) - threshold) / width, min=0.0)
    return sigma_sat * (1.0 - torch.exp(-torch.pow(active, slope)))


def denormalize_params(params: torch.Tensor) -> torch.Tensor:
    """Inverse of ``data.normalize_params`` (recovers the physical values)."""
    raw = params.clone()
    raw[:, 0] *= 20.0
    raw[:, 1] *= 400.0
    raw[:, 2] *= 400.0
    raw[:, 3] = torch.pow(10.0, raw[:, 3] * 30.0 - 30.0)
    raw[:, 4] *= 30.0
    raw[:, 5] *= 100.0
    raw[:, 6] *= 100.0
    raw[:, 7] = torch.pow(10.0, raw[:, 7] * 30.0 - 30.0)
    raw[:, 8] *= 30.0
    return raw


class SEERNetLoss(nn.Module):
    def __init__(self, config: Config = Config()):
        super().__init__()
        self.config = config
        self.mse = nn.MSELoss()
        n = config.spectrum_length
        # Energy / LET grids on which the spectra, cross sections and LET spectrum are defined.
        self.register_buffer("proton_belt_grid", torch.logspace(torch.log10(torch.tensor(0.102)), torch.log10(torch.tensor(389.149)), n))
        self.register_buffer("proton_cosmic_grid", torch.logspace(torch.log10(torch.tensor(10.0)), torch.log10(torch.tensor(30735.270)), n))
        self.register_buffer("heavy_energy_grid", torch.logspace(torch.log10(torch.tensor(10.0)), torch.log10(torch.tensor(29519.648)), n))
        self.register_buffer("let_grid", torch.logspace(torch.log10(torch.tensor(1.647)), torch.log10(torch.tensor(145831.656)), n))
        self.register_buffer("proton_grid", torch.linspace(1.78449, 384.101, config.proton_sigma_points))
        self.register_buffer("heavy_grid", torch.linspace(1683.0, 119683.0, config.heavy_sigma_points))
        # Pre-computed resampling indices used in the rate-convolution term.
        for name, src, dst in [
            ("belt", self.proton_belt_grid, self.proton_grid),
            ("cosmic", self.proton_cosmic_grid, self.proton_grid),
            ("let", self.let_grid, self.heavy_grid),
        ]:
            left, right, weight = _interp_index(src, dst)
            self.register_buffer(f"{name}_left", left)
            self.register_buffer(f"{name}_right", right)
            self.register_buffer(f"{name}_weight", weight)
        target_energy, jac = _energy_to_let_mapping(self.heavy_energy_grid, self.let_grid)
        left, right, weight = _interp_index(self.heavy_energy_grid, target_energy)
        self.register_buffer("let_map_left", left)
        self.register_buffer("let_map_right", right)
        self.register_buffer("let_map_weight", weight)
        self.register_buffer("let_jacobian", jac)

    def forward(self, outputs: dict, targets: dict, params: torch.Tensor):
        cfg, eps = self.config, self.config.eps

        # --- L_data : log-scale MSE against the simulator labels ------------
        shield = self.mse(outputs["shield_spectra"], _target_log(targets["shield_spectra"], eps))
        let = self.mse(outputs["let_spectrum"], _target_log(targets["let_spectrum"], eps))
        sigma = (self.mse(outputs["sigma_proton"], _target_log(targets["sigma_proton"], eps))
                 + self.mse(outputs["sigma_heavy_ion"], _target_log(targets["sigma_heavy_ion"], eps)))
        rate = self.mse(outputs["rates"], _target_log(targets["rates"], eps))
        data_loss = cfg.w_spectrum * (shield + let) + cfg.w_sigma * sigma + cfg.w_rate_data * rate

        # --- L_weibull : cross sections match the analytic Weibull curve ----
        raw = denormalize_params(params)
        sigma_p_calc = _weibull(raw[:, 1:5], self.proton_grid.to(params.device), eps)
        sigma_h_calc = _weibull(raw[:, 5:9], self.heavy_grid.to(params.device), eps)
        weibull_loss = (self.mse(outputs["sigma_proton"], _target_log(sigma_p_calc, eps))
                        + self.mse(outputs["sigma_heavy_ion"], _target_log(sigma_h_calc, eps)))

        # --- L_let : LET spectrum from the predicted shielded heavy-ion spectra
        shield_phys = _to_physical(outputs["shield_spectra"])
        heavy_energy = shield_phys[:, 2:, :].sum(dim=1)
        let_from_shield = _interp(heavy_energy, self.let_map_left, self.let_map_right, self.let_map_weight)
        let_from_shield = let_from_shield * self.let_jacobian.to(params.device, let_from_shield.dtype)
        let_loss = self.mse(outputs["let_spectrum"], _target_log(let_from_shield, eps))

        # --- L_rate : convolve predicted cross sections with predicted spectra
        sigma_p = _to_physical(outputs["sigma_proton"])
        sigma_h = _to_physical(outputs["sigma_heavy_ion"])
        let_spec = _interp(_to_physical(outputs["let_spectrum"]), self.let_left, self.let_right, self.let_weight)
        proton_belt = _interp(shield_phys[:, 0, :], self.belt_left, self.belt_right, self.belt_weight)
        proton_cosmic = _interp(shield_phys[:, 1, :], self.cosmic_left, self.cosmic_right, self.cosmic_weight)
        rate_cosmic = _trapz(proton_cosmic * sigma_p, self.proton_grid)
        rate_belt = _trapz(proton_belt * sigma_p, self.proton_grid)
        rate_heavy = _trapz(let_spec * sigma_h, self.heavy_grid)
        rate_calc = torch.stack([rate_cosmic, rate_belt, rate_heavy, rate_cosmic + rate_belt + rate_heavy], dim=1)
        rate_loss = self.mse(outputs["rates"], _target_log(rate_calc, eps))

        total = data_loss + cfg.w_weibull * weibull_loss + cfg.w_let * let_loss + cfg.w_rate * rate_loss
        components = {
            "data": float(data_loss.detach().cpu()),
            "weibull": float(weibull_loss.detach().cpu()),
            "let": float(let_loss.detach().cpu()),
            "rate": float(rate_loss.detach().cpu()),
            "total": float(total.detach().cpu()),
        }
        return total, components
