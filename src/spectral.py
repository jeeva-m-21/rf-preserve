"""
Frequency-domain spectral analysis probes for 1D temporal and 2D spatial SNN activations.

Mean-centers activations by default (remove_dc=True) so firing-rate differences (DC^2)
do not artificially bias E_low or inflate R_high_low.
"""

import math
from typing import Dict, Tuple
import numpy as np
import torch


def compute_temporal_power_spectrum(
    tensor: torch.Tensor, eps: float = 1e-12, remove_dc: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes 1D temporal power spectrum |F(omega)|^2 over omega in [0, pi]."""
    t_data = tensor.detach().float()
    if remove_dc:
        t_data = t_data - t_data.mean(dim=0, keepdim=True)
    fft_t = torch.fft.rfft(t_data, dim=0, norm="ortho")
    power = fft_t.abs() ** 2
    dims_to_reduce = tuple(range(1, power.dim()))
    mean_power = power.mean(dim=dims_to_reduce).cpu().numpy()
    freqs = np.linspace(0.0, math.pi, len(mean_power))
    return freqs, np.maximum(mean_power, eps)


def compute_spatial_power_spectrum(
    tensor: torch.Tensor, num_bins: int = 8, eps: float = 1e-12, remove_dc: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes radially averaged 2D spatial power spectrum over Omega_r in [0, pi]."""
    t_data = tensor.detach().float()
    if t_data.dim() != 5:
        raise ValueError(f"Expected 5D tensor [T, B, C, H, W], got {t_data.dim()}D.")
    if remove_dc:
        t_data = t_data - t_data.mean(dim=(-2, -1), keepdim=True)
    _, _, _, H, W = t_data.shape

    fft_sp = torch.fft.fftshift(torch.fft.fft2(t_data, dim=(-2, -1), norm="ortho"), dim=(-2, -1))
    power_2d = (fft_sp.abs() ** 2).mean(dim=(0, 1, 2)).cpu().numpy()

    ky = np.fft.fftshift(np.fft.fftfreq(H)) * 2.0 * math.pi
    kx = np.fft.fftshift(np.fft.fftfreq(W)) * 2.0 * math.pi
    ky_grid, kx_grid = np.meshgrid(ky, kx, indexing="ij")
    r_grid = np.minimum(np.sqrt(kx_grid**2 + ky_grid**2), math.pi)

    edges = np.linspace(0.0, math.pi + 1e-6, num_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    radial_power = np.zeros(num_bins, dtype=np.float64)
    for i in range(num_bins):
        mask = (r_grid >= edges[i]) & (r_grid < edges[i + 1])
        radial_power[i] = power_2d[mask].mean() if np.any(mask) else eps

    return centers, np.maximum(radial_power, eps)


def compute_band_energies(freqs: np.ndarray, power: np.ndarray, eps: float = 1e-12) -> Dict[str, float]:
    """Partitions linear power into Low [0, pi/4], Mid (pi/4, pi/2], and High (pi/2, pi] bands."""
    low_mask = freqs <= (math.pi / 4.0 + 1e-9)
    mid_mask = (freqs > math.pi / 4.0 + 1e-9) & (freqs <= math.pi / 2.0 + 1e-9)
    high_mask = freqs > (math.pi / 2.0 + 1e-9)

    e_low = float(power[low_mask].mean()) if np.any(low_mask) else eps
    e_mid = float(power[mid_mask].mean()) if np.any(mid_mask) else eps
    e_high = float(power[high_mask].mean()) if np.any(high_mask) else eps

    return {
        "E_low": e_low,
        "E_mid": e_mid,
        "E_high": e_high,
        "R_high_low": e_high / max(e_low, eps),
    }
