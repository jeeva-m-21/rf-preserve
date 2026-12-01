"""RF-Preserve: Unified single-file core library (neurons, energy, spectral, models, quantization, data)."""

import copy
import math
import os
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset
import torchvision
import torchvision.transforms as T


# =============================================================================
# Fixed-point helpers & Surrogate Gradient
# =============================================================================

def _spike_surrogate(x: torch.Tensor, alpha: float) -> torch.Tensor:
    """TorchScript-compatible Heaviside forward with sigmoid surrogate backward."""
    sg = torch.sigmoid(alpha * x)
    return (x >= 0.0).to(x.dtype).detach() + (sg - sg.detach())


def _quantize_state(x: torch.Tensor, quant_scale: float, quant_max: float) -> torch.Tensor:
    """Symmetric fixed-point state rounding when quant_scale > 0."""
    if quant_scale <= 0.0:
        return x
    return torch.clamp(torch.round(x * quant_scale) / quant_scale, -quant_max, quant_max)


@torch.jit.script
def _rf_coupled_loop(
    x_seq: torch.Tensor,
    a_real: torch.Tensor,
    a_imag: torch.Tensor,
    v_th: torch.Tensor,
    alpha_sg: float,
    damping_lambda: float,
    detach_reset: bool,
    envelope_mode: str,
    no_reset: bool = False,
    quant_scale: float = 0.0,
    quant_max: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Always run recurrence in FP32 to avoid FP16 underflow in sqrt(u^2+v^2+1e-6)
    x32 = x_seq.float()
    ar32 = a_real.float()
    ai32 = a_imag.float()
    vth32 = v_th.float()
    T, B, C, H, W = x32.shape
    u = torch.zeros(B, C, H, W, device=x32.device, dtype=torch.float32)
    v = torch.zeros(B, C, H, W, device=x32.device, dtype=torch.float32)
    spikes = torch.empty_like(x32)
    envelopes = torch.empty_like(x32)
    for t in range(T):
        u_next = ar32 * u - ai32 * v + x32[t]
        v_next = ar32 * v + ai32 * u
        if quant_scale > 0.0:
            u_next = torch.clamp(torch.round(u_next * quant_scale) / quant_scale, -quant_max, quant_max)
            v_next = torch.clamp(torch.round(v_next * quant_scale) / quant_scale, -quant_max, quant_max)
        if envelope_mode == "alphabeta":
            au = u_next.abs()
            av = v_next.abs()
            env = torch.maximum(au, av) + 0.375 * torch.minimum(au, av)
        elif envelope_mode == "l1":
            env = u_next.abs() + v_next.abs()
        else:
            env = torch.sqrt(u_next * u_next + v_next * v_next + 1e-6)
        envelopes[t] = env
        sg = torch.sigmoid(alpha_sg * (u_next - vth32))
        s = (u_next >= vth32).to(torch.float32).detach() + (sg - sg.detach())
        if no_reset:
            u = u_next
            v = v_next
        else:
            s_v = s.detach() if detach_reset else s
            u = u_next - s * vth32
            v = v_next * (1.0 - damping_lambda * s_v)
            if quant_scale > 0.0:
                u = torch.clamp(torch.round(u * quant_scale) / quant_scale, -quant_max, quant_max)
                v = torch.clamp(torch.round(v * quant_scale) / quant_scale, -quant_max, quant_max)
        spikes[t] = s
    return spikes.to(x_seq.dtype), envelopes.to(x_seq.dtype)


@torch.jit.script
def _lif_loop(
    x_seq: torch.Tensor,
    beta: torch.Tensor,
    v_th: torch.Tensor,
    alpha_sg: float,
    scale_input: bool,
    no_reset: bool = False,
    quant_scale: float = 0.0,
    quant_max: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    x32 = x_seq.float()
    b32 = beta.float()
    vth32 = v_th.float()
    T, B, C, H, W = x32.shape
    u = torch.zeros(B, C, H, W, device=x32.device, dtype=torch.float32)
    spikes = torch.empty_like(x32)
    vmems = torch.empty_like(x32)
    for t in range(T):
        inp = (1.0 - b32) * x32[t] if scale_input else x32[t]
        u = b32 * u + inp
        if quant_scale > 0.0:
            u = torch.clamp(torch.round(u * quant_scale) / quant_scale, -quant_max, quant_max)
        vmems[t] = u
        sg = torch.sigmoid(alpha_sg * (u - vth32))
        s = (u >= vth32).to(torch.float32).detach() + (sg - sg.detach())
        if not no_reset:
            u = u - s * vth32
            if quant_scale > 0.0:
                u = torch.clamp(torch.round(u * quant_scale) / quant_scale, -quant_max, quant_max)
        spikes[t] = s
    return spikes.to(x_seq.dtype), vmems.to(x_seq.dtype)


@torch.jit.script
def _prf_loop(
    x_seq: torch.Tensor,
    a_real: torch.Tensor,
    a_imag: torch.Tensor,
    beta_r: torch.Tensor,
    v_th: torch.Tensor,
    alpha_sg: float,
    envelope_mode: str,
    no_reset: bool = False,
    quant_scale: float = 0.0,
    quant_max: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    x32 = x_seq.float()
    ar32 = a_real.float()
    ai32 = a_imag.float()
    br32 = beta_r.float()
    vth32 = v_th.float()
    T, B, C, H, W = x32.shape
    u = torch.zeros(B, C, H, W, device=x32.device, dtype=torch.float32)
    v = torch.zeros(B, C, H, W, device=x32.device, dtype=torch.float32)
    r = torch.zeros(B, C, H, W, device=x32.device, dtype=torch.float32)
    spikes = torch.empty_like(x32)
    envelopes = torch.empty_like(x32)
    for t in range(T):
        u_next = ar32 * u - ai32 * v + x32[t]
        v_next = ar32 * v + ai32 * u
        if quant_scale > 0.0:
            u_next = torch.clamp(torch.round(u_next * quant_scale) / quant_scale, -quant_max, quant_max)
            v_next = torch.clamp(torch.round(v_next * quant_scale) / quant_scale, -quant_max, quant_max)
        if envelope_mode == "alphabeta":
            au = u_next.abs()
            av = v_next.abs()
            env = torch.maximum(au, av) + 0.375 * torch.minimum(au, av)
        elif envelope_mode == "l1":
            env = u_next.abs() + v_next.abs()
        else:
            env = torch.sqrt(u_next * u_next + v_next * v_next + 1e-6)
        envelopes[t] = env
        if no_reset:
            sg = torch.sigmoid(alpha_sg * (u_next - vth32))
            s = (u_next >= vth32).to(torch.float32).detach() + (sg - sg.detach())
        else:
            sg = torch.sigmoid(alpha_sg * (u_next - r - vth32))
            s = (u_next - r >= vth32).to(torch.float32).detach() + (sg - sg.detach())
            r = br32 * r + s * vth32
            if quant_scale > 0.0:
                r = torch.clamp(torch.round(r * quant_scale) / quant_scale, -quant_max, quant_max)
        u = u_next
        v = v_next
        spikes[t] = s
    return spikes.to(x_seq.dtype), envelopes.to(x_seq.dtype)


@torch.jit.script
def _epbrf_loop(
    x_seq: torch.Tensor,
    a_real: torch.Tensor,
    a_imag: torch.Tensor,
    q_decay: torch.Tensor,
    v_th: float,
    alpha_sg: float,
    envelope_mode: str,
    no_reset: bool = False,
    quant_scale: float = 0.0,
    quant_max: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    x32 = x_seq.float()
    ar32 = a_real.float()
    ai32 = a_imag.float()
    qd32 = q_decay.float()
    T, B, C, H, W = x32.shape
    u = torch.zeros(B, C, H, W, device=x32.device, dtype=torch.float32)
    v = torch.zeros(B, C, H, W, device=x32.device, dtype=torch.float32)
    q = torch.zeros(B, C, H, W, device=x32.device, dtype=torch.float32)
    spikes = torch.empty_like(x32)
    envelopes = torch.empty_like(x32)
    for t in range(T):
        if no_reset:
            u_next = ar32 * u - ai32 * v + x32[t]
            v_next = ar32 * v + ai32 * u
        else:
            damp = 1.0 / (1.0 + q)
            u_next = damp * (ar32 * u - ai32 * v) + x32[t]
            v_next = damp * (ar32 * v + ai32 * u)
        if quant_scale > 0.0:
            u_next = torch.clamp(torch.round(u_next * quant_scale) / quant_scale, -quant_max, quant_max)
            v_next = torch.clamp(torch.round(v_next * quant_scale) / quant_scale, -quant_max, quant_max)
        if envelope_mode == "alphabeta":
            au = u_next.abs()
            av = v_next.abs()
            env = torch.maximum(au, av) + 0.375 * torch.minimum(au, av)
        elif envelope_mode == "l1":
            env = u_next.abs() + v_next.abs()
        else:
            env = torch.sqrt(u_next * u_next + v_next * v_next + 1e-6)
        envelopes[t] = env
        if no_reset:
            sg = torch.sigmoid(alpha_sg * (u_next - v_th))
            s = (u_next >= v_th).to(torch.float32).detach() + (sg - sg.detach())
        else:
            theta_eff = v_th + q
            sg = torch.sigmoid(alpha_sg * (u_next - theta_eff))
            s = (u_next >= theta_eff).to(torch.float32).detach() + (sg - sg.detach())
            q = qd32 * q + s
            if quant_scale > 0.0:
                q = torch.clamp(torch.round(q * quant_scale) / quant_scale, -quant_max, quant_max)
        u = u_next
        v = v_next
        spikes[t] = s
    return spikes.to(x_seq.dtype), envelopes.to(x_seq.dtype)


class SigmoidSurrogate(torch.autograd.Function):
    """Heaviside forward pass with Sigmoid surrogate gradient backward pass."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float = 4.0) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return (x >= 0.0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        (x,) = ctx.saved_tensors
        sg = torch.sigmoid(ctx.alpha * x)
        return grad_output * (ctx.alpha * sg * (1.0 - sg)), None


def _normalize_shape(x_seq: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Converts [T, B, C] or [T, B, C, N] to [T, B, C, H, W]."""
    orig_dim = x_seq.dim()
    if orig_dim == 3:
        return x_seq.unsqueeze(-1).unsqueeze(-1), orig_dim
    if orig_dim == 4:
        return x_seq.unsqueeze(-1), orig_dim
    if orig_dim == 5:
        return x_seq, orig_dim
    raise ValueError(f"Expected 3D, 4D, or 5D tensor, got {orig_dim}D.")


def _restore_shape(out: torch.Tensor, orig_dim: int) -> torch.Tensor:
    if orig_dim == 3:
        return out.squeeze(-1).squeeze(-1)
    if orig_dim == 4:
        return out.squeeze(-1)
    return out


def _compute_envelope(u: torch.Tensor, v: torch.Tensor, envelope_mode: str) -> torch.Tensor:
    if envelope_mode == "alphabeta":
        au, av = u.abs(), v.abs()
        return torch.maximum(au, av) + 0.375 * torch.minimum(au, av)
    if envelope_mode == "l1":
        return u.abs() + v.abs()
    return torch.sqrt(u * u + v * v + 1e-6)


def spatial_laplacian_2d(xt: torch.Tensor, gamma_sp: torch.Tensor) -> torch.Tensor:
    """8-neighbor 2D spatial high-pass residual with exact DC invariance."""
    low_pass = F.avg_pool2d(xt, kernel_size=3, stride=1, padding=1, count_include_pad=False)
    return xt + gamma_sp * (xt - low_pass)


def channel_laplacian_1d(xt: torch.Tensor, gamma_sp: torch.Tensor) -> torch.Tensor:
    """2-neighbor 1D frequency/channel high-pass residual on [N, C, 1, 1] with exact DC invariance."""
    N, C = xt.shape[0], xt.shape[1]
    x_1d = xt.view(N, 1, C)
    low_pass = F.avg_pool1d(x_1d, kernel_size=3, stride=1, padding=1, count_include_pad=False).view(N, C, 1, 1)
    return xt + gamma_sp * (xt - low_pass)


# =============================================================================
# Section from src/neurons.py
# =============================================================================

class LIFNode(nn.Module):
    """1st-order discrete-time LIF neuron with learnable decay beta in (0.1, 0.95)."""

    def __init__(
        self,
        channels: int,
        v_th: float = 1.0,
        alpha_sg: float = 4.0,
        init_beta: float = 1.5,
        scale_input: bool = False,
        learnable_vth: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.v_th = float(v_th)
        self.alpha_sg = float(alpha_sg)
        self.scale_input = scale_input
        self.learnable_vth = bool(learnable_vth)
        self.raw_beta = nn.Parameter(torch.full((1, channels, 1, 1), init_beta))
        if self.learnable_vth:
            self.raw_vth = nn.Parameter(torch.full((1, channels, 1, 1), math.log(max(v_th, 1e-3))))
        else:
            self.raw_vth = None
        self._aux_mode: Optional[str] = None
        self._last_aux: Optional[torch.Tensor] = None
        self._terminal_no_reset: bool = False
        # Fixed-point quantization state (set by quantize_model_fixed_point)
        self._quant_scale: float = 0.0
        self._quant_max: float = 0.0
        self.register_buffer("_q_beta", None, persistent=False)

    def get_vth(self, device: torch.device) -> torch.Tensor:
        if self.raw_vth is not None:
            return torch.clamp(self.raw_vth.float().exp(), min=0.25, max=4.0)
        return torch.tensor(self.v_th, device=device, dtype=torch.float32)

    def get_beta(self) -> torch.Tensor:
        if self._q_beta is not None:
            return self._q_beta.float()
        return 0.1 + 0.85 * torch.sigmoid(self.raw_beta.float())

    def forward_with_vmem(
        self,
        x_seq: torch.Tensor,
        rec_weight: Optional[torch.Tensor] = None,
        no_reset: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (spikes, pre_reset_vmem). When no_reset=True, acts as symmetric non-spiking LI."""
        x_seq, orig_dim = _normalize_shape(x_seq)
        T, B, C, H, W = x_seq.shape
        with torch.amp.autocast("cuda", enabled=False):
            beta = self.get_beta()
            vth = self.get_vth(x_seq.device)
            if rec_weight is None:
                spikes, vmems = _lif_loop(
                    x_seq, beta, vth, self.alpha_sg, self.scale_input,
                    no_reset, self._quant_scale, self._quant_max,
                )
                return _restore_shape(spikes, orig_dim), _restore_shape(vmems, orig_dim)
            x_seq = x_seq.float()
            rw = rec_weight.float()

            u = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            s = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            spikes, vmems = [], []
            for t in range(T):
                xt = x_seq[t]
                if rw is not None and t > 0:
                    xt = xt + F.linear(s.reshape(B, C), rw).view(B, C, 1, 1)
                inp = (1.0 - beta) * xt if self.scale_input else xt
                u = _quantize_state(beta * u + inp, self._quant_scale, self._quant_max)
                vmems.append(u)
                s = _spike_surrogate(u - vth, self.alpha_sg)
                if not no_reset:
                    u = _quantize_state(u - s * vth, self._quant_scale, self._quant_max)
                spikes.append(s)
            return _restore_shape(torch.stack(spikes, dim=0), orig_dim), _restore_shape(
                torch.stack(vmems, dim=0), orig_dim
            )

    def forward(self, x_seq: torch.Tensor, rec_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        no_rst = self._terminal_no_reset and (self._aux_mode is not None)
        spikes, vmems = self.forward_with_vmem(x_seq, rec_weight=rec_weight, no_reset=no_rst)
        if self._aux_mode is not None:
            self._last_aux = vmems.abs() if self._aux_mode == "vmem_abs_mean" else vmems
        return spikes


class TwoStateLIFNode(nn.Module):
    """
    Capacity-matched 2-compartment real-pole LIF control (3 params/channel, 2 states).
      d[t] = beta1 * d[t-1] + x[t]
      u[t] = beta2 * u[t-1] + w_ds * d[t] + (1 - w_ds) * x[t]
    All eigenvalues remain strictly real.
    """

    def __init__(self, channels: int, v_th: float = 1.0, alpha_sg: float = 4.0, scale_input: bool = False):
        super().__init__()
        self.channels = channels
        self.v_th = float(v_th)
        self.alpha_sg = float(alpha_sg)
        self.scale_input = scale_input
        self.raw_beta1 = nn.Parameter(torch.full((1, channels, 1, 1), 1.5))
        self.raw_beta2 = nn.Parameter(torch.full((1, channels, 1, 1), 1.5))
        self.raw_couple = nn.Parameter(torch.full((1, channels, 1, 1), -2.5))
        self._aux_mode: Optional[str] = None
        self._last_aux: Optional[torch.Tensor] = None
        self._terminal_no_reset: bool = False
        self._quant_scale: float = 0.0
        self._quant_max: float = 0.0
        self.register_buffer("_q_beta1", None, persistent=False)
        self.register_buffer("_q_beta2", None, persistent=False)
        self.register_buffer("_q_w_ds", None, persistent=False)

    def forward_with_vmem(
        self,
        x_seq: torch.Tensor,
        rec_weight: Optional[torch.Tensor] = None,
        no_reset: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_seq, orig_dim = _normalize_shape(x_seq)
        T, B, C, H, W = x_seq.shape
        with torch.amp.autocast("cuda", enabled=False):
            x_seq = x_seq.float()
            rw = rec_weight.float() if rec_weight is not None else None
            beta1 = self._q_beta1.float() if self._q_beta1 is not None else (0.1 + 0.85 * torch.sigmoid(self.raw_beta1.float()))
            beta2 = self._q_beta2.float() if self._q_beta2 is not None else (0.1 + 0.85 * torch.sigmoid(self.raw_beta2.float()))
            w_ds = self._q_w_ds.float() if self._q_w_ds is not None else torch.sigmoid(self.raw_couple.float())

            d = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            u = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            s = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            spikes, vmems = [], []
            for t in range(T):
                xt = x_seq[t]
                if rw is not None and t > 0:
                    xt = xt + F.linear(s.reshape(B, C), rw).view(B, C, 1, 1)
                inp = (1.0 - beta1) * xt if self.scale_input else xt
                d = _quantize_state(beta1 * d + inp, self._quant_scale, self._quant_max)
                u = _quantize_state(beta2 * u + w_ds * d + (1.0 - w_ds) * inp, self._quant_scale, self._quant_max)
                vmems.append(u)
                s = _spike_surrogate(u - self.v_th, self.alpha_sg)
                if not no_reset:
                    u = _quantize_state(u - s * self.v_th, self._quant_scale, self._quant_max)
                    d = _quantize_state(d * (1.0 - 0.5 * s.detach()), self._quant_scale, self._quant_max)
                spikes.append(s)
            return _restore_shape(torch.stack(spikes, dim=0), orig_dim), _restore_shape(
                torch.stack(vmems, dim=0), orig_dim
            )

    def forward(self, x_seq: torch.Tensor, rec_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        no_rst = self._terminal_no_reset and (self._aux_mode is not None)
        spikes, vmems = self.forward_with_vmem(x_seq, rec_weight=rec_weight, no_reset=no_rst)
        if self._aux_mode is not None:
            self._last_aux = vmems.abs() if self._aux_mode == "vmem_abs_mean" else vmems
        return spikes


class SpatioTemporalRFNode(nn.Module):
    """
    RF-Preserve: 2nd-order underdamped complex resonator (exact polar rotation, ||R_c||_2 <= 0.95)
    with optional 1D/2D Laplacian pre-filter and I/Q envelope extraction.
    """

    def __init__(
        self,
        channels: int,
        v_th: float = 1.0,
        alpha_sg: float = 4.0,
        spatial_mode: str = "2d",
        damping_lambda: float = 0.5,
        init_rho: float = 1.5,
        omega_init_range: Tuple[float, float] = (-2.5, 2.5),
        init_gamma: float = 0.2,
        detach_reset: bool = False,
        omega_zero_frac: float = 0.0,
        freeze_zero_omega: bool = False,
        learnable_vth: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.v_th = float(v_th)
        self.alpha_sg = float(alpha_sg)
        self.spatial_mode = spatial_mode.lower().strip()
        if self.spatial_mode not in ("2d", "1d", "none"):
            raise ValueError(f"spatial_mode must be '2d', '1d', or 'none', got '{spatial_mode}'")
        self.damping_lambda = float(damping_lambda)
        self.detach_reset = detach_reset
        self.omega_zero_frac = float(omega_zero_frac)
        self.freeze_zero_omega = bool(freeze_zero_omega)
        self.learnable_vth = bool(learnable_vth)

        self.raw_rho = nn.Parameter(torch.full((1, channels, 1, 1), init_rho))
        n_zero = int(round(channels * self.omega_zero_frac))
        zero_mask = torch.zeros(1, channels, 1, 1, dtype=torch.bool)
        if n_zero > 0:
            raw_omega_init = torch.empty(1, channels, 1, 1)
            zero_mask[:, :n_zero] = True
            raw_omega_init[:, :n_zero] = -10.0 if self.freeze_zero_omega else -4.0
            if channels - n_zero > 0:
                raw_omega_init[:, n_zero:] = torch.linspace(
                    omega_init_range[0], omega_init_range[1], channels - n_zero
                ).view(1, -1, 1, 1)
        else:
            raw_omega_init = torch.linspace(omega_init_range[0], omega_init_range[1], channels).view(1, channels, 1, 1)
        self.register_buffer("omega_zero_mask", zero_mask)
        self.raw_omega = nn.Parameter(raw_omega_init)
        if self.spatial_mode in ("2d", "1d"):
            g_clamped = min(max(float(init_gamma), 1e-4), 1.0 - 1e-4)
            init_logit = math.log(g_clamped / (1.0 - g_clamped))
            self.raw_gamma = nn.Parameter(torch.full((1, channels, 1, 1), init_logit))
        if self.learnable_vth:
            self.raw_vth = nn.Parameter(torch.full((1, channels, 1, 1), math.log(max(v_th, 1e-3))))
        else:
            self.raw_vth = None
        self._aux_mode: Optional[str] = None
        self._last_aux: Optional[torch.Tensor] = None
        self._terminal_no_reset: bool = False
        self._quant_scale: float = 0.0
        self._quant_max: float = 0.0
        self.register_buffer("_q_a_real", None, persistent=False)
        self.register_buffer("_q_a_imag", None, persistent=False)

    def get_vth(self, device: torch.device) -> torch.Tensor:
        if self.raw_vth is not None:
            return torch.clamp(self.raw_vth.float().exp(), min=0.25, max=4.0)
        return torch.tensor(self.v_th, device=device, dtype=torch.float32)

    def get_rotation_coeffs(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._q_a_real is not None and self._q_a_imag is not None:
            return self._q_a_real.float(), self._q_a_imag.float()
        rho = 0.1 + 0.85 * torch.sigmoid(self.raw_rho.float())
        omega = math.pi * torch.sigmoid(self.raw_omega.float())
        if self.freeze_zero_omega and self.omega_zero_mask.any():
            omega = torch.where(self.omega_zero_mask, torch.zeros_like(omega), omega)
        return rho * torch.cos(omega), rho * torch.sin(omega)

    def forward_with_iq(
        self,
        x_seq: torch.Tensor,
        envelope_mode: str = "l2",
        rec_weight: Optional[torch.Tensor] = None,
        no_reset: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (spikes, iq_envelope) supporting 'l2', 'alphabeta', and 'l1'."""
        x_seq, orig_dim = _normalize_shape(x_seq)
        T, B, C, H, W = x_seq.shape

        with torch.amp.autocast("cuda", enabled=False):
            x_seq = x_seq.float()
            rw = rec_weight.float() if rec_weight is not None else None
            if self.spatial_mode == "2d" and (H > 2 and W > 2):
                gamma_sp = torch.sigmoid(self.raw_gamma.float())
                x_seq = spatial_laplacian_2d(x_seq.reshape(T * B, C, H, W), gamma_sp).reshape(T, B, C, H, W)
            elif self.spatial_mode == "1d" and C > 2:
                gamma_sp = torch.sigmoid(self.raw_gamma.float())
                x_seq = channel_laplacian_1d(x_seq.reshape(T * B, C, H, W), gamma_sp).reshape(T, B, C, H, W)

            a_real, a_imag = self.get_rotation_coeffs()
            vth = self.get_vth(x_seq.device)

            if rw is None:
                spikes, envelopes = _rf_coupled_loop(
                    x_seq,
                    a_real,
                    a_imag,
                    vth,
                    self.alpha_sg,
                    self.damping_lambda,
                    self.detach_reset,
                    envelope_mode,
                    no_reset,
                    self._quant_scale,
                    self._quant_max,
                )
                return _restore_shape(spikes, orig_dim), _restore_shape(envelopes, orig_dim)

            u = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            v = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            s = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            spikes, envelopes = [], []
            for t in range(T):
                xt = x_seq[t]
                if t > 0:
                    xt = xt + F.linear(s.reshape(B, C), rw).view(B, C, 1, 1)
                u_next = _quantize_state(a_real * u - a_imag * v + xt, self._quant_scale, self._quant_max)
                v_next = _quantize_state(a_real * v + a_imag * u, self._quant_scale, self._quant_max)
                envelopes.append(_compute_envelope(u_next, v_next, envelope_mode))
                s = _spike_surrogate(u_next - vth, self.alpha_sg)
                if no_reset:
                    u, v = u_next, v_next
                else:
                    s_v = s.detach() if self.detach_reset else s
                    u = _quantize_state(u_next - s * vth, self._quant_scale, self._quant_max)
                    v = _quantize_state(v_next * (1.0 - self.damping_lambda * s_v), self._quant_scale, self._quant_max)
                spikes.append(s)
            return _restore_shape(torch.stack(spikes, dim=0), orig_dim), _restore_shape(
                torch.stack(envelopes, dim=0), orig_dim
            )

    def forward(self, x_seq: torch.Tensor, rec_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        env_mode = self._aux_mode if self._aux_mode in ("l2", "alphabeta", "l1") else "l2"
        no_rst = self._terminal_no_reset and (self._aux_mode is not None)
        spikes, envelopes = self.forward_with_iq(x_seq, envelope_mode=env_mode, rec_weight=rec_weight, no_reset=no_rst)
        if self._aux_mode is not None:
            self._last_aux = envelopes
        return spikes


class BRFNode(nn.Module):
    """
    Forward-Euler Balanced Resonate-and-Fire (BRF) neuron (Higuchi et al., ICML 2024).
    Supports fair quadrature readout via forward_with_iq() and _aux_mode.
    """

    def __init__(
        self,
        channels: int,
        v_th: float = 1.0,
        alpha_sg: float = 4.0,
        dt: float = 0.1,
        q_decay_range: Tuple[float, float] = (0.5, 0.95),
        b_offset_range: Tuple[float, float] = (0.2, 2.0),
    ):
        super().__init__()
        self.channels = channels
        self.v_th = float(v_th)
        self.alpha_sg = float(alpha_sg)
        self.dt = float(dt)
        self.q_decay_range = q_decay_range
        self.b_offset_range = b_offset_range

        self.raw_omega = nn.Parameter(torch.linspace(-1.5, 1.5, channels).view(1, channels, 1, 1))
        self.raw_b = nn.Parameter(torch.full((1, channels, 1, 1), 0.5))
        self.raw_q_decay = nn.Parameter(torch.full((1, channels, 1, 1), 1.0))
        self._aux_mode: Optional[str] = None
        self._last_aux: Optional[torch.Tensor] = None
        self._terminal_no_reset: bool = False
        self._quant_scale: float = 0.0
        self._quant_max: float = 0.0

    def forward_with_iq(
        self,
        x_seq: torch.Tensor,
        envelope_mode: str = "l2",
        rec_weight: Optional[torch.Tensor] = None,
        no_reset: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_seq, orig_dim = _normalize_shape(x_seq)
        T, B, C, H, W = x_seq.shape
        with torch.amp.autocast("cuda", enabled=False):
            x_seq = x_seq.float()
            rw = rec_weight.float() if rec_weight is not None else None
            omega = 0.5 + 9.5 * torch.sigmoid(self.raw_omega.float())  # rad/s
            sqrt_term = torch.sqrt(torch.clamp(1.0 - (self.dt * omega) ** 2, min=1e-4))
            p_bound = (-1.0 + sqrt_term) / self.dt
            b_min = (-1.0 - sqrt_term) / self.dt + 1e-3
            b_lo, b_hi = self.b_offset_range
            b = torch.clamp(p_bound - (b_lo + (b_hi - b_lo) * torch.sigmoid(self.raw_b.float())), min=b_min)
            q_lo, q_hi = self.q_decay_range
            q_decay = q_lo + (q_hi - q_lo) * torch.sigmoid(self.raw_q_decay.float())

            u = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            v = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            q = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            s = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)

            spikes, envelopes = [], []
            for t in range(T):
                xt = x_seq[t]
                if rw is not None and t > 0:
                    xt = xt + F.linear(s.reshape(B, C), rw).view(B, C, 1, 1)
                b_t = b if no_reset else torch.clamp(b - q, min=b_min)
                u_next = _quantize_state(u + self.dt * (b_t * u - omega * v) + xt, self._quant_scale, self._quant_max)
                v_next = _quantize_state(v + self.dt * (omega * u + b_t * v), self._quant_scale, self._quant_max)
                envelopes.append(_compute_envelope(u_next, v_next, envelope_mode))
                theta_eff = self.v_th if no_reset else (self.v_th + q)
                s = _spike_surrogate(u_next - theta_eff, self.alpha_sg)
                if not no_reset:
                    q = _quantize_state(q_decay * q + s, self._quant_scale, self._quant_max)
                u, v = u_next, v_next
                spikes.append(s)

            return _restore_shape(torch.stack(spikes, dim=0), orig_dim), _restore_shape(
                torch.stack(envelopes, dim=0), orig_dim
            )

    def forward(self, x_seq: torch.Tensor, rec_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        env_mode = self._aux_mode if self._aux_mode in ("l2", "alphabeta", "l1") else "l2"
        no_rst = self._terminal_no_reset and (self._aux_mode is not None)
        spikes, envelopes = self.forward_with_iq(x_seq, envelope_mode=env_mode, rec_weight=rec_weight, no_reset=no_rst)
        if self._aux_mode is not None:
            self._last_aux = envelopes
        return spikes


class ExactPolarBRFNode(nn.Module):
    """
    Exact-Polar Balanced Resonate-and-Fire (Control removing BRF's forward-Euler ceiling).
    Combines full-Nyquist exact rotation (omega in (0, pi), ||R_c||_2 <= 0.95) with BRF's
    adaptive refractory trace q[t] and smooth multiplicative contraction damp = 1 / (1 + q[t]).
    """

    def __init__(
        self,
        channels: int,
        v_th: float = 1.0,
        alpha_sg: float = 4.0,
        init_rho: float = 1.5,
        omega_init_range: Tuple[float, float] = (-2.5, 2.5),
        q_decay_range: Tuple[float, float] = (0.5, 0.95),
    ):
        super().__init__()
        self.channels = channels
        self.v_th = float(v_th)
        self.alpha_sg = float(alpha_sg)
        self.q_decay_range = q_decay_range

        self.raw_rho = nn.Parameter(torch.full((1, channels, 1, 1), init_rho))
        self.raw_omega = nn.Parameter(
            torch.linspace(omega_init_range[0], omega_init_range[1], channels).view(1, channels, 1, 1)
        )
        self.raw_q_decay = nn.Parameter(torch.full((1, channels, 1, 1), 1.0))
        self._aux_mode: Optional[str] = None
        self._last_aux: Optional[torch.Tensor] = None
        self._terminal_no_reset: bool = False
        self._quant_scale: float = 0.0
        self._quant_max: float = 0.0
        self.register_buffer("_q_a_real", None, persistent=False)
        self.register_buffer("_q_a_imag", None, persistent=False)
        self.register_buffer("_q_q_decay", None, persistent=False)

    def get_rotation_coeffs(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._q_a_real is not None and self._q_a_imag is not None:
            return self._q_a_real.float(), self._q_a_imag.float()
        rho = 0.1 + 0.85 * torch.sigmoid(self.raw_rho.float())
        omega = math.pi * torch.sigmoid(self.raw_omega.float())
        return rho * torch.cos(omega), rho * torch.sin(omega)

    def get_q_decay(self) -> torch.Tensor:
        if self._q_q_decay is not None:
            return self._q_q_decay.float()
        q_lo, q_hi = self.q_decay_range
        return q_lo + (q_hi - q_lo) * torch.sigmoid(self.raw_q_decay.float())

    def forward_with_iq(
        self,
        x_seq: torch.Tensor,
        envelope_mode: str = "l2",
        rec_weight: Optional[torch.Tensor] = None,
        no_reset: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_seq, orig_dim = _normalize_shape(x_seq)
        T, B, C, H, W = x_seq.shape
        with torch.amp.autocast("cuda", enabled=False):
            a_real, a_imag = self.get_rotation_coeffs()
            q_decay = self.get_q_decay()
            if rec_weight is None:
                spikes, envelopes = _epbrf_loop(
                    x_seq, a_real, a_imag, q_decay, self.v_th, self.alpha_sg,
                    envelope_mode, no_reset, self._quant_scale, self._quant_max,
                )
                return _restore_shape(spikes, orig_dim), _restore_shape(envelopes, orig_dim)
            x_seq = x_seq.float()
            rw = rec_weight.float()

            u = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            v = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            q = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            s = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)

            spikes, envelopes = [], []
            for t in range(T):
                xt = x_seq[t]
                if rw is not None and t > 0:
                    xt = xt + F.linear(s.reshape(B, C), rw).view(B, C, 1, 1)
                if no_reset:
                    u_next = _quantize_state(a_real * u - a_imag * v + xt, self._quant_scale, self._quant_max)
                    v_next = _quantize_state(a_real * v + a_imag * u, self._quant_scale, self._quant_max)
                else:
                    damp = 1.0 / (1.0 + q)
                    u_next = _quantize_state(damp * (a_real * u - a_imag * v) + xt, self._quant_scale, self._quant_max)
                    v_next = _quantize_state(damp * (a_real * v + a_imag * u), self._quant_scale, self._quant_max)
                envelopes.append(_compute_envelope(u_next, v_next, envelope_mode))
                theta_eff = self.v_th if no_reset else (self.v_th + q)
                s = _spike_surrogate(u_next - theta_eff, self.alpha_sg)
                if not no_reset:
                    q = _quantize_state(q_decay * q + s, self._quant_scale, self._quant_max)
                u, v = u_next, v_next
                spikes.append(s)

            return _restore_shape(torch.stack(spikes, dim=0), orig_dim), _restore_shape(
                torch.stack(envelopes, dim=0), orig_dim
            )

    def forward(self, x_seq: torch.Tensor, rec_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        env_mode = self._aux_mode if self._aux_mode in ("l2", "alphabeta", "l1") else "l2"
        no_rst = self._terminal_no_reset and (self._aux_mode is not None)
        spikes, envelopes = self.forward_with_iq(x_seq, envelope_mode=env_mode, rec_weight=rec_weight, no_reset=no_rst)
        if self._aux_mode is not None:
            self._last_aux = envelopes
        return spikes


class PRFNode(nn.Module):
    """
    Parallel Resonate-and-Fire (PRF) neuron (Huang et al., 2024).
    Decouples complex subthreshold recurrence z[t] = lambda * z[t-1] + x[t]
    from spike reset via an independent refractory trace r[t] = beta_r * r[t-1] + s[t] * v_th.
    """

    def __init__(
        self,
        channels: int,
        v_th: float = 1.0,
        alpha_sg: float = 4.0,
        init_rho: float = 1.5,
        omega_init_range: Tuple[float, float] = (-2.5, 2.5),
        learnable_vth: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.v_th = float(v_th)
        self.alpha_sg = float(alpha_sg)
        self.learnable_vth = bool(learnable_vth)

        self.raw_rho = nn.Parameter(torch.full((1, channels, 1, 1), init_rho))
        self.raw_omega = nn.Parameter(
            torch.linspace(omega_init_range[0], omega_init_range[1], channels).view(1, channels, 1, 1)
        )
        self.raw_beta_r = nn.Parameter(torch.full((1, channels, 1, 1), 1.0))
        if self.learnable_vth:
            self.raw_vth = nn.Parameter(torch.full((1, channels, 1, 1), math.log(max(v_th, 1e-3))))
        else:
            self.raw_vth = None
        self._aux_mode: Optional[str] = None
        self._last_aux: Optional[torch.Tensor] = None
        self._terminal_no_reset: bool = False
        self._quant_scale: float = 0.0
        self._quant_max: float = 0.0
        self.register_buffer("_q_a_real", None, persistent=False)
        self.register_buffer("_q_a_imag", None, persistent=False)
        self.register_buffer("_q_beta_r", None, persistent=False)

    def get_vth(self, device: torch.device) -> torch.Tensor:
        if self.raw_vth is not None:
            return torch.clamp(self.raw_vth.float().exp(), min=0.25, max=4.0)
        return torch.tensor(self.v_th, device=device, dtype=torch.float32)

    def get_rotation_coeffs(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._q_a_real is not None and self._q_a_imag is not None:
            return self._q_a_real.float(), self._q_a_imag.float()
        rho = 0.1 + 0.85 * torch.sigmoid(self.raw_rho.float())
        omega = math.pi * torch.sigmoid(self.raw_omega.float())
        return rho * torch.cos(omega), rho * torch.sin(omega)

    def get_beta_r(self) -> torch.Tensor:
        if self._q_beta_r is not None:
            return self._q_beta_r.float()
        return 0.1 + 0.85 * torch.sigmoid(self.raw_beta_r.float())

    def forward_with_iq(
        self,
        x_seq: torch.Tensor,
        envelope_mode: str = "l2",
        rec_weight: Optional[torch.Tensor] = None,
        no_reset: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_seq, orig_dim = _normalize_shape(x_seq)
        T, B, C, H, W = x_seq.shape
        with torch.amp.autocast("cuda", enabled=False):
            a_real, a_imag = self.get_rotation_coeffs()
            beta_r = self.get_beta_r()
            vth = self.get_vth(x_seq.device)
            if rec_weight is None:
                spikes, envelopes = _prf_loop(
                    x_seq, a_real, a_imag, beta_r, vth, self.alpha_sg,
                    envelope_mode, no_reset, self._quant_scale, self._quant_max,
                )
                return _restore_shape(spikes, orig_dim), _restore_shape(envelopes, orig_dim)
            x_seq = x_seq.float()
            rw = rec_weight.float()

            u = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            v = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            r = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            s = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)

            spikes, envelopes = [], []
            for t in range(T):
                xt = x_seq[t]
                if rw is not None and t > 0:
                    xt = xt + F.linear(s.reshape(B, C), rw).view(B, C, 1, 1)
                u_next = _quantize_state(a_real * u - a_imag * v + xt, self._quant_scale, self._quant_max)
                v_next = _quantize_state(a_real * v + a_imag * u, self._quant_scale, self._quant_max)
                envelopes.append(_compute_envelope(u_next, v_next, envelope_mode))
                if no_reset:
                    s = _spike_surrogate(u_next - vth, self.alpha_sg)
                else:
                    s = _spike_surrogate(u_next - r - vth, self.alpha_sg)
                    r = _quantize_state(beta_r * r + s * vth, self._quant_scale, self._quant_max)
                u, v = u_next, v_next
                spikes.append(s)

            return _restore_shape(torch.stack(spikes, dim=0), orig_dim), _restore_shape(
                torch.stack(envelopes, dim=0), orig_dim
            )

    def forward(self, x_seq: torch.Tensor, rec_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        env_mode = self._aux_mode if self._aux_mode in ("l2", "alphabeta", "l1") else "l2"
        no_rst = self._terminal_no_reset and (self._aux_mode is not None)
        spikes, envelopes = self.forward_with_iq(x_seq, envelope_mode=env_mode, rec_weight=rec_weight, no_reset=no_rst)
        if self._aux_mode is not None:
            self._last_aux = envelopes
        return spikes


class HybridRFNode(nn.Module):
    """
    Hybrid DC-Anchored Filterbank: partitions channels into:
      - n_dc = channels - n_rf real 1st-order LIF channels (DC anchor, 1 state word)
      - n_rf = round(channels * p_rf) complex 2nd-order exact-rotation RF/PRF channels
    Supports full FP32 recurrence for both 'coupled' and 'prf', symmetric terminal_no_reset
    on BOTH DC and RF branches, and optional per-branch thresholds.
    """

    def __init__(
        self,
        channels: int,
        p_rf: float = 0.5,
        v_th: float = 1.0,
        v_th_dc: Optional[float] = None,
        v_th_rf: Optional[float] = None,
        learnable_vth: bool = False,
        alpha_sg: float = 4.0,
        damping_lambda: float = 0.5,
        detach_reset: bool = False,
        rf_type: str = "coupled",
        signed_dc: bool = False,
        terminal_no_reset: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.p_rf = float(p_rf)
        self.n_rf = int(round(channels * self.p_rf))
        self.n_dc = channels - self.n_rf
        self.rf_type = rf_type.lower().strip()
        th_dc = float(v_th if v_th_dc is None else v_th_dc)
        th_rf = float(v_th if v_th_rf is None else v_th_rf)

        self.dc_node = (
            LIFNode(self.n_dc, v_th=th_dc, alpha_sg=alpha_sg, scale_input=False, learnable_vth=learnable_vth)
            if self.n_dc > 0
            else None
        )
        if self.n_rf > 0:
            if self.rf_type == "prf":
                self.rf_node = PRFNode(self.n_rf, v_th=th_rf, alpha_sg=alpha_sg, learnable_vth=learnable_vth)
            elif self.rf_type == "exact_polar_brf":
                self.rf_node = ExactPolarBRFNode(self.n_rf, v_th=th_rf, alpha_sg=alpha_sg)
            else:
                self.rf_node = SpatioTemporalRFNode(
                    self.n_rf,
                    v_th=th_rf,
                    alpha_sg=alpha_sg,
                    spatial_mode="none",
                    damping_lambda=damping_lambda,
                    detach_reset=detach_reset,
                    learnable_vth=learnable_vth,
                )
        else:
            self.rf_node = None
        self._aux_mode: Optional[str] = None
        self._last_aux: Optional[torch.Tensor] = None
        self.signed_dc = bool(signed_dc)
        self.terminal_no_reset = bool(terminal_no_reset)

    def _forward_recurrent_split(
        self,
        x_seq: torch.Tensor,
        rec_weight: torch.Tensor,
        envelope_mode: str = "l2",
        no_reset: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Unified FP32 recurrent loop supporting coupled RF, PRF, and ExactPolarBRF + I/Q aux."""
        x_n, orig_dim = _normalize_shape(x_seq)
        T, B, C, H, W = x_n.shape
        with torch.amp.autocast("cuda", enabled=False):
            x_n = x_n.float()
            rw = rec_weight.float()
            beta = self.dc_node.get_beta()
            vth_dc = self.dc_node.get_vth(x_n.device)
            a_r, a_i = self.rf_node.get_rotation_coeffs()
            vth_rf = (
                self.rf_node.get_vth(x_n.device)
                if hasattr(self.rf_node, "get_vth")
                else torch.tensor(self.rf_node.v_th, device=x_n.device, dtype=torch.float32)
            )
            beta_r = self.rf_node.get_beta_r() if self.rf_type == "prf" else None
            q_decay = self.rf_node.get_q_decay() if self.rf_type == "exact_polar_brf" else None

            qs_dc, qm_dc = self.dc_node._quant_scale, self.dc_node._quant_max
            qs_rf, qm_rf = self.rf_node._quant_scale, self.rf_node._quant_max

            u_dc = torch.zeros(B, self.n_dc, H, W, device=x_n.device, dtype=torch.float32)
            u_rf = torch.zeros(B, self.n_rf, H, W, device=x_n.device, dtype=torch.float32)
            v_rf = torch.zeros(B, self.n_rf, H, W, device=x_n.device, dtype=torch.float32)
            r_rf = torch.zeros(B, self.n_rf, H, W, device=x_n.device, dtype=torch.float32)
            s_prev = torch.zeros(B, C, H, W, device=x_n.device, dtype=torch.float32)

            spikes, auxs = [], []
            for t in range(T):
                xt = x_n[t]
                if t > 0:
                    xt = xt + F.linear(s_prev.reshape(B, C), rw).view(B, C, 1, 1)
                x_dc, x_rf = torch.split(xt, [self.n_dc, self.n_rf], dim=1)

                # DC anchor branch (1-word LIF)
                u_dc = _quantize_state(beta * u_dc + x_dc, qs_dc, qm_dc)
                dc_feat = u_dc if self.signed_dc else u_dc.abs()
                s_dc = _spike_surrogate(u_dc - vth_dc, self.dc_node.alpha_sg)
                if not no_reset:
                    u_dc = _quantize_state(u_dc - s_dc * vth_dc, qs_dc, qm_dc)

                # RF/PRF/ExactPolarBRF branch
                if self.rf_type == "exact_polar_brf" and not no_reset:
                    damp = 1.0 / (1.0 + r_rf)
                    u_next = _quantize_state(damp * (a_r * u_rf - a_i * v_rf) + x_rf, qs_rf, qm_rf)
                    v_next = _quantize_state(damp * (a_r * v_rf + a_i * u_rf), qs_rf, qm_rf)
                else:
                    u_next = _quantize_state(a_r * u_rf - a_i * v_rf + x_rf, qs_rf, qm_rf)
                    v_next = _quantize_state(a_r * v_rf + a_i * u_rf, qs_rf, qm_rf)

                env_rf = _compute_envelope(u_next, v_next, envelope_mode)

                if self.rf_type == "prf":
                    if no_reset:
                        s_rf = _spike_surrogate(u_next - vth_rf, self.rf_node.alpha_sg)
                    else:
                        s_rf = _spike_surrogate(u_next - r_rf - vth_rf, self.rf_node.alpha_sg)
                        r_rf = _quantize_state(beta_r * r_rf + s_rf * vth_rf, qs_rf, qm_rf)
                    u_rf, v_rf = u_next, v_next
                elif self.rf_type == "exact_polar_brf":
                    theta_eff = vth_rf if no_reset else (vth_rf + r_rf)
                    s_rf = _spike_surrogate(u_next - theta_eff, self.rf_node.alpha_sg)
                    if not no_reset:
                        r_rf = _quantize_state(q_decay * r_rf + s_rf, qs_rf, qm_rf)
                    u_rf, v_rf = u_next, v_next
                else:
                    s_rf = _spike_surrogate(u_next - vth_rf, self.rf_node.alpha_sg)
                    if no_reset:
                        u_rf, v_rf = u_next, v_next
                    else:
                        s_v = s_rf.detach() if self.rf_node.detach_reset else s_rf
                        u_rf = _quantize_state(u_next - s_rf * vth_rf, qs_rf, qm_rf)
                        v_rf = _quantize_state(
                            v_next * (1.0 - self.rf_node.damping_lambda * s_v), qs_rf, qm_rf
                        )

                s_prev = torch.cat([s_dc, s_rf], dim=1)
                spikes.append(s_prev)
                auxs.append(torch.cat([dc_feat, env_rf], dim=1))

            return _restore_shape(torch.stack(spikes, dim=0), orig_dim), _restore_shape(
                torch.stack(auxs, dim=0), orig_dim
            )

    def forward_with_iq(
        self,
        x_seq: torch.Tensor,
        envelope_mode: str = "l2",
        rec_weight: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.n_rf == 0:
            s, v = self.dc_node.forward_with_vmem(x_seq, rec_weight=rec_weight, no_reset=self.terminal_no_reset)
            return s, v if self.signed_dc else v.abs()
        if self.n_dc == 0:
            return self.rf_node.forward_with_iq(
                x_seq, envelope_mode=envelope_mode, rec_weight=rec_weight, no_reset=self.terminal_no_reset
            )
        if rec_weight is not None:
            return self._forward_recurrent_split(
                x_seq, rec_weight=rec_weight, envelope_mode=envelope_mode, no_reset=self.terminal_no_reset
            )
        x_dc, x_rf = torch.split(x_seq, [self.n_dc, self.n_rf], dim=2)
        s_dc, v_dc = self.dc_node.forward_with_vmem(x_dc, no_reset=self.terminal_no_reset)
        s_rf, env_rf = self.rf_node.forward_with_iq(
            x_rf, envelope_mode=envelope_mode, no_reset=self.terminal_no_reset
        )
        dc_feat = v_dc if self.signed_dc else v_dc.abs()
        return torch.cat([s_dc, s_rf], dim=2), torch.cat([dc_feat, env_rf], dim=2)

    def forward(self, x_seq: torch.Tensor, rec_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self._aux_mode is not None:
            env_mode = self._aux_mode if self._aux_mode in ("l2", "alphabeta", "l1") else "l2"
            s, aux = self.forward_with_iq(x_seq, envelope_mode=env_mode, rec_weight=rec_weight)
            self._last_aux = aux
            return s
        if self.n_rf == 0:
            return self.dc_node(x_seq, rec_weight=rec_weight)
        if self.n_dc == 0:
            return self.rf_node(x_seq, rec_weight=rec_weight)
        if rec_weight is not None:
            s, _ = self._forward_recurrent_split(x_seq, rec_weight=rec_weight, envelope_mode="l2", no_reset=False)
            return s
        x_dc, x_rf = torch.split(x_seq, [self.n_dc, self.n_rf], dim=2)
        return torch.cat([self.dc_node(x_dc), self.rf_node(x_rf)], dim=2)


def compute_branch_fr_loss(
    taps: Dict[int, torch.Tensor],
    model: nn.Module,
    target_fr: float = 0.15,
    weight_dc: float = 1.0,
    weight_rf: float = 0.0,
) -> torch.Tensor:
    """
    Optional mild firing-rate regularizer (e.g., to curb excess LIF tonic firing on SHD/CWRU)
    penalizing only excess firing rate above target_fr: relu(fr - target_fr)^2.
    """
    device = next(model.parameters()).device
    loss = torch.zeros((), device=device)
    count = 0
    nodes = []
    if hasattr(model, "stem_node"):
        nodes.append((1, model.stem_node))
    if hasattr(model, "blocks"):
        for idx, blk in enumerate(model.blocks, start=2):
            if hasattr(blk, "node"):
                nodes.append((idx, blk.node))
    node_map = dict(nodes)
    for layer_idx, h in taps.items():
        node = node_map.get(layer_idx, None)
        if isinstance(node, HybridRFNode) and node.n_dc > 0 and node.n_rf > 0:
            fr_dc = h[:, :, : node.n_dc].mean()
            fr_rf = h[:, :, node.n_dc :].mean()
            if weight_dc > 0.0:
                loss = loss + weight_dc * F.relu(fr_dc - target_fr).pow(2)
            if weight_rf > 0.0:
                loss = loss + weight_rf * F.relu(fr_rf - target_fr).pow(2)
            count += 1
        elif weight_dc > 0.0:
            fr = h.mean()
            loss = loss + weight_dc * F.relu(fr - target_fr).pow(2)
            count += 1
    return loss / max(count, 1)


# =============================================================================
# Fixed-Point INT16 / INT8 Quantization Verification
# =============================================================================

def _quantize_tensor_symmetric(w: torch.Tensor, bits: int, per_channel: bool = True) -> torch.Tensor:
    qmax = float((1 << (bits - 1)) - 1)
    if per_channel and w.dim() >= 2:
        dims = tuple(range(1, w.dim()))
        max_abs = w.detach().abs().amax(dim=dims, keepdim=True)
        scale = torch.where(max_abs < 1e-12, torch.ones_like(max_abs), max_abs / qmax)
        q = torch.clamp(torch.round(w / scale), -qmax, qmax) * scale
        return torch.where(max_abs < 1e-12, torch.zeros_like(q), q)
    max_abs = float(w.detach().abs().max().item())
    if max_abs < 1e-12:
        return torch.zeros_like(w)
    scale = max_abs / qmax
    return torch.clamp(torch.round(w / scale), -qmax, qmax) * scale


def _quantize_complex_pole(
    a_real: torch.Tensor, a_imag: torch.Tensor, coeff_bits: int, r_max: float = 0.95
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Quantizes (a_real, a_imag) to signed Q1.(bits-1) fixed-point and enforces
    strict Euclidean contraction norm sqrt(a_q^2 + b_q^2) <= r_max.
    """
    frac_scale = float(1 << (coeff_bits - 1))  # Q1.15 -> 32768, Q1.7 -> 128
    qmax = frac_scale - 1.0
    ar_int = torch.clamp(torch.round(a_real * frac_scale), -qmax, qmax)
    ai_int = torch.clamp(torch.round(a_imag * frac_scale), -qmax, qmax)

    r_lim = r_max * frac_scale
    norm = torch.sqrt(ar_int * ar_int + ai_int * ai_int)
    exceed = norm > r_lim
    if exceed.any():
        shrink = (r_lim / torch.clamp(norm, min=1e-6)) * (1.0 - 1e-6)
        ar_int = torch.where(exceed, torch.trunc(ar_int * shrink), ar_int)
        ai_int = torch.where(exceed, torch.trunc(ai_int * shrink), ai_int)

    return ar_int / frac_scale, ai_int / frac_scale


@torch.no_grad()
def _bn_affine_params(bn: nn.Module) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns (scale, shift) such that BN(x) = scale * x + shift in eval mode."""
    mean = bn.running_mean.float()
    var = bn.running_var.float()
    inv_std = torch.rsqrt(var + bn.eps)
    gamma = bn.weight.float() if (bn.affine and bn.weight is not None) else torch.ones_like(mean)
    beta = bn.bias.float() if (bn.affine and bn.bias is not None) else torch.zeros_like(mean)
    scale = gamma * inv_std
    shift = beta - mean * scale
    return scale, shift


@torch.no_grad()
def _fold_bn_after_layer(layer: nn.Module, bn: nn.Module) -> None:
    """Folds y = BN(layer(x)) into layer.weight and layer.bias (Conv1d, Conv2d, Linear)."""
    scale, shift = _bn_affine_params(bn)
    w = layer.weight.float()
    b = layer.bias.float() if layer.bias is not None else torch.zeros(w.shape[0], device=w.device, dtype=torch.float32)

    view_shape = [-1] + [1] * (w.dim() - 1)
    w_fold = w * scale.view(*view_shape)
    b_fold = b * scale + shift

    layer.weight.copy_(w_fold.to(layer.weight.dtype))
    if layer.bias is None:
        layer.bias = nn.Parameter(b_fold.to(layer.weight.dtype))
    else:
        layer.bias.copy_(b_fold.to(layer.bias.dtype))


@torch.no_grad()
def _fold_bn_before_linear(bn: nn.Module, linear: nn.Linear) -> None:
    """Folds y = Linear(BN(x)) into linear.weight (column scaling) and linear.bias."""
    scale, shift = _bn_affine_params(bn)
    w = linear.weight.float()  # [out_features, in_features]
    b = linear.bias.float() if linear.bias is not None else torch.zeros(w.shape[0], device=w.device, dtype=torch.float32)

    w_fold = w * scale.view(1, -1)
    b_fold = b + torch.matmul(w, shift)

    linear.weight.copy_(w_fold.to(linear.weight.dtype))
    if linear.bias is None:
        linear.bias = nn.Parameter(b_fold.to(linear.weight.dtype))
    else:
        linear.bias.copy_(b_fold.to(linear.bias.dtype))


@torch.no_grad()
def fold_all_batchnorms(model: nn.Module) -> int:
    """Folds all stem, block, and readout BatchNorm1d/2d layers in-place. Returns folded count."""
    folded = 0
    # 1. Stem BN (after stem_fc or stem_conv)
    if hasattr(model, "stem_bn") and isinstance(model.stem_bn, (nn.BatchNorm1d, nn.BatchNorm2d)):
        stem_layer = getattr(model, "stem_conv", None) or getattr(model, "stem_fc", None)
        if stem_layer is not None:
            _fold_bn_after_layer(stem_layer, model.stem_bn)
            model.stem_bn = nn.Identity()
            folded += 1

    # 2. Block BNs (after block.fc or block.conv)
    if hasattr(model, "blocks"):
        for blk in model.blocks:
            if hasattr(blk, "bn") and isinstance(blk.bn, (nn.BatchNorm1d, nn.BatchNorm2d)):
                layer = getattr(blk, "conv", None) or getattr(blk, "fc", None)
                if layer is not None:
                    _fold_bn_after_layer(layer, blk.bn)
                    blk.bn = nn.Identity()
                    folded += 1

    # 3. Readout BN (before classifier)
    if (
        hasattr(model, "readout_bn")
        and isinstance(model.readout_bn, nn.BatchNorm1d)
        and hasattr(model, "classifier")
        and isinstance(model.classifier, nn.Linear)
    ):
        _fold_bn_before_linear(model.readout_bn, model.classifier)
        model.readout_bn = nn.Identity()
        folded += 1

    return folded


@torch.no_grad()
def quantize_model_fixed_point(
    model: nn.Module,
    weight_bits: int = 16,
    state_bits: int = 16,
    state_int_bits: int = 6,
    r_max: float = 0.95,
    fold_bn: bool = True,
) -> Tuple[nn.Module, Dict[str, float]]:
    """
    Returns a deep-copied model with:
      1) All BatchNorm1d/2d layers folded into adjacent Linear/Conv1d/Conv2d weights & biases,
      2) Folded weights & biases quantized symmetrically to `weight_bits`,
      3) Pole/decay coefficients quantized with strict ||R_q||_2 <= r_max,
      4) Per-step fixed-point state rounding enabled on all neuron recurrences.
    """
    q_model = copy.deepcopy(model)
    q_model.eval()

    bn_folded = fold_all_batchnorms(q_model) if fold_bn else 0
    remaining_bn = sum(1 for m in q_model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)))

    frac_bits = max(1, state_bits - state_int_bits - 1)
    state_scale = float(1 << frac_bits)
    state_max = float((1 << (state_bits - 1)) - 1) / state_scale
    coeff_scale = float(1 << (state_bits - 1))
    coeff_qmax = coeff_scale - 1.0

    max_pole_norm = 0.0
    n_poles = 0

    for mod in q_model.modules():
        if isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            mod.weight.copy_(_quantize_tensor_symmetric(mod.weight, weight_bits))
            if mod.bias is not None:
                mod.bias.copy_(_quantize_tensor_symmetric(mod.bias, weight_bits))
        elif isinstance(mod, LIFNode):
            beta = mod.get_beta()
            cap = min(coeff_qmax, math.floor(r_max * coeff_scale))
            mod._q_beta = (torch.clamp(torch.round(beta * coeff_scale), 0.0, cap) / coeff_scale).to(mod.raw_beta.device)
            mod._quant_scale = state_scale
            mod._quant_max = state_max
        elif isinstance(mod, TwoStateLIFNode):
            b1 = 0.1 + 0.85 * torch.sigmoid(mod.raw_beta1.float())
            b2 = 0.1 + 0.85 * torch.sigmoid(mod.raw_beta2.float())
            w_ds = torch.sigmoid(mod.raw_couple.float())
            cap = min(coeff_qmax, math.floor(r_max * coeff_scale))
            mod._q_beta1 = (torch.clamp(torch.round(b1 * coeff_scale), 0.0, cap) / coeff_scale).to(mod.raw_beta1.device)
            mod._q_beta2 = (torch.clamp(torch.round(b2 * coeff_scale), 0.0, cap) / coeff_scale).to(mod.raw_beta2.device)
            mod._q_w_ds = (torch.clamp(torch.round(w_ds * coeff_scale), 0.0, coeff_qmax) / coeff_scale).to(mod.raw_couple.device)
            mod._quant_scale = state_scale
            mod._quant_max = state_max
        elif isinstance(mod, (SpatioTemporalRFNode, PRFNode, ExactPolarBRFNode)):
            ar, ai = mod.get_rotation_coeffs()
            ar_q, ai_q = _quantize_complex_pole(ar, ai, coeff_bits=state_bits, r_max=r_max)
            mod._q_a_real = ar_q.to(mod.raw_rho.device)
            mod._q_a_imag = ai_q.to(mod.raw_rho.device)
            mod._quant_scale = state_scale
            mod._quant_max = state_max
            norm_max = float(torch.sqrt(ar_q * ar_q + ai_q * ai_q).max().item())
            max_pole_norm = max(max_pole_norm, norm_max)
            n_poles += int(ar_q.numel())
            if isinstance(mod, PRFNode):
                br = mod.get_beta_r()
                cap = min(coeff_qmax, math.floor(r_max * coeff_scale))
                mod._q_beta_r = (torch.clamp(torch.round(br * coeff_scale), 0.0, cap) / coeff_scale).to(mod.raw_beta_r.device)
            elif isinstance(mod, ExactPolarBRFNode):
                qd = mod.get_q_decay()
                cap = min(coeff_qmax, math.floor(r_max * coeff_scale))
                mod._q_q_decay = (torch.clamp(torch.round(qd * coeff_scale), 0.0, cap) / coeff_scale).to(mod.raw_q_decay.device)
        elif isinstance(mod, BRFNode):
            mod._quant_scale = state_scale
            mod._quant_max = state_max

    stats = {
        "bn_folded_count": float(bn_folded),
        "remaining_bn_count": float(remaining_bn),
        "weight_bits": float(weight_bits),
        "state_bits": float(state_bits),
        "state_frac_bits": float(frac_bits),
        "state_max_val": float(state_max),
        "max_quantized_pole_norm": float(max_pole_norm),
        "num_quantized_poles": float(n_poles),
    }
    return q_model, stats


# =============================================================================
# Section from src/energy.py
# =============================================================================

E_MAC_PJ = 4.6
E_AC_PJ = 0.9
E_MULT_PJ = 3.7
E_ADD_PJ = 0.9
E_CMP_PJ = 0.9
E_SRAM_READ_32_PJ = 5.0
E_SRAM_RW_PJ = 10.0  # 5.0 pJ read + 5.0 pJ write per 32-bit state word per timestep

# Bit-width-consistent fixed-point W8/S16 constants (45nm CMOS, Horowitz 2014)
E_MULT_W8S16_PJ = 0.2    # 8-bit INT8 multiply
E_ADD_W8S16_PJ = 0.1     # 16-bit integer add
E_CMP_W8S16_PJ = 0.1     # 16-bit integer compare
E_MAC_W8S16_PJ = E_MULT_W8S16_PJ + E_ADD_W8S16_PJ  # 0.3 pJ
E_AC_W8S16_PJ = 0.1      # 16-bit integer sparse accumulation
E_SRAM_READ_16_PJ = 2.5
E_SRAM_READ_8_PJ = 1.25
E_SRAM_RW_16_PJ = 5.0    # 2.5 pJ read + 2.5 pJ write per 16-bit state word per timestep

# Exact per-neuron-timestep primitive op counts: (mults, adds, cmps)
SOMATIC_OPS = {
    LIFNode: (1, 2, 1),               # 1 mult + 2 add + 1 cmp -> 6.4 pJ (FP32) | 0.5 pJ (W8/S16)
    TwoStateLIFNode: (4, 5, 1),       # 2 decays + coupling + reset -> 20.2 pJ (FP32) | 1.4 pJ (W8/S16)
    SpatioTemporalRFNode: (5, 5, 1),  # 2x2 rotation + damping -> 23.9 pJ (FP32) | 1.6 pJ (W8/S16)
    PRFNode: (5, 6, 1),               # 2x2 rotation + refractory trace -> 24.8 pJ (FP32) | 1.7 pJ (W8/S16)
    ExactPolarBRFNode: (7, 6, 1),     # exact-polar + damp + q -> 32.2 pJ (FP32) | 2.1 pJ (W8/S16)
    BRFNode: (7, 8, 1),               # true Higuchi BRF -> 34.0 pJ (FP32) | 2.3 pJ (W8/S16)
}

SOMATIC_PJ = {
    cls: m * E_MULT_PJ + a * E_ADD_PJ + c * E_CMP_PJ
    for cls, (m, a, c) in SOMATIC_OPS.items()
}
SOMATIC_W8S16_PJ = {
    cls: m * E_MULT_W8S16_PJ + a * E_ADD_W8S16_PJ + c * E_CMP_W8S16_PJ
    for cls, (m, a, c) in SOMATIC_OPS.items()
}

STATE_WORDS = {
    LIFNode: 1,
    TwoStateLIFNode: 2,
    SpatioTemporalRFNode: 2,
    BRFNode: 3,
    ExactPolarBRFNode: 3,
    PRFNode: 3,
}

# Per-channel dynamics parameter words read per timestep (channel-shared across H*W in 2D convs)
PARAM_WORDS = {
    LIFNode: 1,               # beta
    TwoStateLIFNode: 3,       # beta1, beta2, w_ds
    SpatioTemporalRFNode: 2,  # a_real, a_imag
    BRFNode: 3,               # omega, b, q_decay
    ExactPolarBRFNode: 3,     # a_real, a_imag, q_decay
    PRFNode: 3,               # a_real, a_imag, beta_r
}


def _layer_macs(layer: nn.Module, inp_shape: tuple) -> Tuple[int, bool]:
    """Returns (macs, includes_time_axis)."""
    if isinstance(layer, nn.Conv2d):
        c_in, h_in, w_in = inp_shape[-3:]
        kh, kw = layer.kernel_size if isinstance(layer.kernel_size, tuple) else (layer.kernel_size, layer.kernel_size)
        ph, pw = layer.padding if isinstance(layer.padding, tuple) else (layer.padding, layer.padding)
        sh, sw = layer.stride if isinstance(layer.stride, tuple) else (layer.stride, layer.stride)
        dh, dw = layer.dilation if isinstance(layer.dilation, tuple) else (layer.dilation, layer.dilation)
        h_out = (h_in + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        w_out = (w_in + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        return int(kh * kw * (c_in // layer.groups) * layer.out_channels * h_out * w_out), False
    if isinstance(layer, nn.Conv1d):
        # Input is [B, C_in, T], so L_out already covers all T timesteps!
        c_in, l_in = inp_shape[-2:]
        k = layer.kernel_size[0] if isinstance(layer.kernel_size, tuple) else layer.kernel_size
        p = layer.padding[0] if isinstance(layer.padding, tuple) else layer.padding
        s = layer.stride[0] if isinstance(layer.stride, tuple) else layer.stride
        d = layer.dilation[0] if isinstance(layer.dilation, tuple) else layer.dilation
        l_out = (l_in + 2 * p - d * (k - 1) - 1) // s + 1
        return int(k * (c_in // layer.groups) * layer.out_channels * l_out), True
    if isinstance(layer, nn.Linear):
        return int(layer.in_features * layer.out_features), False
    return 0, False


def _base_node_name(name: str) -> str:
    if name.endswith(".dc"):
        return name[:-3]
    if name.endswith(".rf"):
        return name[:-3]
    return name


class EnergyMeter:
    """Profiles synaptic, somatic, dendritic, state-SRAM, param-SRAM, and weight-SRAM (W32/W16/W8) 45nm energy."""

    def __init__(self, model: nn.Module):
        self.model = model
        self._hooks = []
        self.syn_macs = []
        self.neuron_stats = []
        self._register()

    def _register(self):
        hybrid_children = set()
        for mod in self.model.modules():
            if isinstance(mod, HybridRFNode):
                for child in mod.children():
                    hybrid_children.add(id(child))

        for name, mod in self.model.named_modules():
            if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                def syn_hook(m, inp, out, n=name):
                    macs, includes_t = _layer_macs(m, inp[0].shape)
                    self.syn_macs.append((n, macs, includes_t, inp[0].detach()))
                self._hooks.append(mod.register_forward_hook(syn_hook))
            elif isinstance(
                mod, (LIFNode, TwoStateLIFNode, BRFNode, ExactPolarBRFNode, SpatioTemporalRFNode, PRFNode)
            ):
                if id(mod) in hybrid_children:
                    continue
                def neu_hook(m, inp, out, n=name):
                    s = out.detach()
                    self.neuron_stats.append(
                        (n, type(m), getattr(m, "spatial_mode", "none"), tuple(s.shape), float(s.mean().item()))
                    )
                self._hooks.append(mod.register_forward_hook(neu_hook))
            elif isinstance(mod, HybridRFNode):
                def hyb_hook(m, inp, out, n=name):
                    s = out.detach()
                    if m.n_dc > 0:
                        s_dc = s[:, :, : m.n_dc]
                        self.neuron_stats.append(
                            (n + ".dc", LIFNode, "none", tuple(s_dc.shape), float(s_dc.mean().item()))
                        )
                    if m.n_rf > 0:
                        s_rf = s[:, :, m.n_dc :]
                        self.neuron_stats.append(
                            (n + ".rf", type(m.rf_node), "none", tuple(s_rf.shape), float(s_rf.mean().item()))
                        )
                self._hooks.append(mod.register_forward_hook(hyb_hook))

    def reset(self):
        self.syn_macs.clear()
        self.neuron_stats.clear()

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    @torch.no_grad()
    def measure(self, x_seq: torch.Tensor) -> Dict[str, float]:
        self.reset()
        self.model.eval()
        _ = self.model(x_seq)

        T = x_seq.shape[0]
        syn_pj, ann_pj, total_sops, total_dense_macs = 0.0, 0.0, 0.0, 0.0

        for idx, (name, macs_val, includes_t, inp_tensor) in enumerate(self.syn_macs):
            is_classifier = "classifier" in name
            steps = 1 if (is_classifier or includes_t) else T
            ann_pj += macs_val * steps * E_MAC_PJ
            if idx == 0 or is_classifier:
                dense = macs_val * steps
                total_dense_macs += dense
                syn_pj += dense * E_MAC_PJ
            else:
                fr = float((inp_tensor > 0).float().mean().item())
                sops = macs_val * steps * fr
                total_sops += sops
                syn_pj += sops * E_AC_PJ

        # Fixed Bug #1: Channel-weighted firing rate across ALL sub-branches of stem_node (dc + rf)
        rec_fc = getattr(self.model, "rec_fc", None)
        if rec_fc is not None and self.neuron_stats:
            rec_macs = int(rec_fc.in_features * rec_fc.out_features)
            stem_prefix = _base_node_name(self.neuron_stats[0][0])
            stem_spikes, stem_elems = 0.0, 0.0
            for n_name, _, _, s_shape, fr in self.neuron_stats:
                if _base_node_name(n_name) == stem_prefix:
                    n_elems = 1
                    for d in s_shape[2:]:
                        n_elems *= d
                    stem_spikes += fr * n_elems
                    stem_elems += n_elems
            stem_fr = stem_spikes / max(stem_elems, 1.0)
            ann_pj += rec_macs * T * E_MAC_PJ
            sops_rec = rec_macs * T * stem_fr
            total_sops += sops_rec
            syn_pj += sops_rec * E_AC_PJ

        soma_pj, dend_pj, sram_pj, param_sram_pj = 0.0, 0.0, 0.0, 0.0
        soma_w8s16_pj, dend_w8s16_pj, sram_16_pj, param_sram_16_pj = 0.0, 0.0, 0.0, 0.0
        total_weighted_spikes, total_weighted_elems = 0.0, 0.0
        dc_spikes, dc_elems = 0.0, 0.0
        rf_spikes, rf_elems = 0.0, 0.0

        for n_name, n_cls, s_mode, s_shape, fr in self.neuron_stats:
            t_steps = s_shape[0]
            c_channels = s_shape[2]
            n_neurons = 1
            for d in s_shape[2:]:
                n_neurons *= d
            n_steps = t_steps * n_neurons

            total_weighted_spikes += fr * n_steps
            total_weighted_elems += n_steps
            if n_name.endswith(".dc") or n_cls in (LIFNode, TwoStateLIFNode):
                dc_spikes += fr * n_steps
                dc_elems += n_steps
            else:
                rf_spikes += fr * n_steps
                rf_elems += n_steps

            soma_pj += n_steps * SOMATIC_PJ[n_cls]
            soma_w8s16_pj += n_steps * SOMATIC_W8S16_PJ[n_cls]
            sram_pj += n_steps * STATE_WORDS[n_cls] * E_SRAM_RW_PJ
            sram_16_pj += n_steps * STATE_WORDS[n_cls] * E_SRAM_RW_16_PJ
            # Channel-level parameter SRAM reads (shared across spatial H*W in 2D convs)
            param_sram_pj += t_steps * c_channels * PARAM_WORDS[n_cls] * E_SRAM_READ_32_PJ
            param_sram_16_pj += t_steps * c_channels * PARAM_WORDS[n_cls] * E_SRAM_READ_16_PJ
            if s_mode == "2d":
                dend_pj += n_steps * (2 * E_MULT_PJ + 9 * E_ADD_PJ)
                dend_w8s16_pj += n_steps * (2 * E_MULT_W8S16_PJ + 9 * E_ADD_W8S16_PJ)
            elif s_mode == "1d":
                dend_pj += n_steps * (2 * E_MULT_PJ + 3 * E_ADD_PJ)
                dend_w8s16_pj += n_steps * (2 * E_MULT_W8S16_PJ + 3 * E_ADD_W8S16_PJ)

        readout_pj, readout_w8s16_pj = 0.0, 0.0
        ro_mode = getattr(self.model, "readout_mode", "flatten")
        if ro_mode in ("iq_envelope", "iq_alphabeta", "iq_l1", "vmem_mean", "vmem_abs_mean") and self.neuron_stats:
            last_prefix = _base_node_name(self.neuron_stats[-1][0])
            for n_name, n_cls, _, s_shape, _ in self.neuron_stats:
                if _base_node_name(n_name) != last_prefix:
                    continue
                n_steps = s_shape[0]
                for d in s_shape[2:]:
                    n_steps *= d
                if n_cls in (LIFNode, TwoStateLIFNode) or ro_mode in ("iq_l1", "vmem_mean", "vmem_abs_mean"):
                    readout_pj += n_steps * E_ADD_PJ
                    readout_w8s16_pj += n_steps * E_ADD_W8S16_PJ
                elif ro_mode == "iq_alphabeta":
                    # max + min (1 cmp) + 0.375=1/4+1/8 shift-add (2 adds) + temporal accum (1 add)
                    readout_pj += n_steps * (3 * E_ADD_PJ + E_CMP_PJ)  # 3.6 pJ
                    readout_w8s16_pj += n_steps * (3 * E_ADD_W8S16_PJ + E_CMP_W8S16_PJ)  # 0.4 pJ
                else:
                    readout_pj += n_steps * (2 * E_MULT_PJ + 2 * E_ADD_PJ + 4.0)  # 9.2 pJ + ~4.0 pJ Sqrt
                    readout_w8s16_pj += n_steps * (2 * E_MULT_W8S16_PJ + 2 * E_ADD_W8S16_PJ + 1.0)

        compute_pj = syn_pj + soma_pj + dend_pj + readout_pj
        total_pj = compute_pj + sram_pj
        syn_w8s16_pj = total_dense_macs * E_MAC_W8S16_PJ + total_sops * E_AC_W8S16_PJ
        compute_w8s16_pj = syn_w8s16_pj + soma_w8s16_pj + dend_w8s16_pj + readout_w8s16_pj
        weight_fetches = total_dense_macs + total_sops
        weight_sram_32_pj = weight_fetches * E_SRAM_READ_32_PJ   # 5.0 pJ per 32-bit weight read
        weight_sram_16_pj = weight_fetches * E_SRAM_READ_16_PJ   # 2.5 pJ per 16-bit INT16 weight read
        weight_sram_8_pj = weight_fetches * E_SRAM_READ_8_PJ     # 1.25 pJ per 8-bit INT8 weight read

        return {
            "compute_uj": compute_pj * 1e-6,
            "sram_uj": sram_pj * 1e-6,
            "param_sram_uj": param_sram_pj * 1e-6,
            "total_uj": total_pj * 1e-6,
            "weight_sram_32_uj": weight_sram_32_pj * 1e-6,
            "weight_sram_16_uj": weight_sram_16_pj * 1e-6,
            "weight_sram_8_uj": weight_sram_8_pj * 1e-6,
            "total_with_weight_sram_uj": (total_pj + weight_sram_32_pj) * 1e-6,
            "total_with_weight_sram_16_uj": (total_pj + weight_sram_16_pj) * 1e-6,
            "total_with_weight_sram_8_uj": (total_pj + weight_sram_8_pj) * 1e-6,
            "compute_w8s16_uj": compute_w8s16_pj * 1e-6,
            "sram_16_uj": sram_16_pj * 1e-6,
            "param_sram_16_uj": param_sram_16_pj * 1e-6,
            "total_w8s16_uj": (compute_w8s16_pj + sram_16_pj + weight_sram_8_pj) * 1e-6,
            "total_w8s16_with_param_uj": (compute_w8s16_pj + sram_16_pj + param_sram_16_pj + weight_sram_8_pj) * 1e-6,
            "total_with_param_and_weight_sram_32_uj": (total_pj + param_sram_pj + weight_sram_32_pj) * 1e-6,
            "total_with_param_and_weight_sram_16_uj": (total_pj + param_sram_pj + weight_sram_16_pj) * 1e-6,
            "total_with_param_and_weight_sram_8_uj": (total_pj + param_sram_pj + weight_sram_8_pj) * 1e-6,
            "synaptic_uj": syn_pj * 1e-6,
            "somatic_uj": soma_pj * 1e-6,
            "dendritic_uj": dend_pj * 1e-6,
            "readout_uj": readout_pj * 1e-6,
            "ann_equiv_uj": ann_pj * 1e-6,
            "eer_compute": ann_pj / max(compute_pj, 1e-12),
            "eer_total": ann_pj / max(total_pj, 1e-12),
            "sops_millions": total_sops * 1e-6,
            "mean_fr": float(total_weighted_spikes / max(total_weighted_elems, 1.0)),
            "fr_dc": float(dc_spikes / max(dc_elems, 1.0)) if dc_elems > 0 else 0.0,
            "fr_rf": float(rf_spikes / max(rf_elems, 1.0)) if rf_elems > 0 else 0.0,
        }


# =============================================================================
# Section from src/spectral.py
# =============================================================================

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


# =============================================================================
# Section from src/models.py
# =============================================================================

def create_neuron(
    neuron_type: str,
    channels: int,
    v_th: float = 1.0,
    v_th_dc: Optional[float] = None,
    v_th_rf: Optional[float] = None,
    learnable_vth: bool = False,
    alpha_sg: float = 4.0,
    scale_input: bool = False,
    omega_init_range: Tuple[float, float] = (-2.5, 2.5),
    init_gamma: float = 0.2,
    damping_lambda: float = 0.5,
    detach_reset: bool = False,
    brf_kwargs: Optional[Dict] = None,
) -> nn.Module:
    key = neuron_type.lower().strip()
    if key in ("lif", "maxformer"):
        return LIFNode(
            channels=channels, v_th=v_th, alpha_sg=alpha_sg, scale_input=scale_input, learnable_vth=learnable_vth
        )
    if key.startswith("maxpool_"):
        return create_neuron(
            key[len("maxpool_"):],
            channels=channels,
            v_th=v_th,
            v_th_dc=v_th_dc,
            v_th_rf=v_th_rf,
            learnable_vth=learnable_vth,
            alpha_sg=alpha_sg,
            scale_input=scale_input,
            omega_init_range=omega_init_range,
            init_gamma=init_gamma,
            damping_lambda=damping_lambda,
            detach_reset=detach_reset,
            brf_kwargs=brf_kwargs,
        )
    if key == "twostate":
        return TwoStateLIFNode(channels=channels, v_th=v_th, alpha_sg=alpha_sg, scale_input=scale_input)
    if key == "brf":
        return BRFNode(channels=channels, v_th=v_th, alpha_sg=alpha_sg, **(brf_kwargs or {}))
    if key in ("exact_polar_brf", "brf_exact", "ep_brf"):
        return ExactPolarBRFNode(
            channels=channels, v_th=v_th, alpha_sg=alpha_sg, omega_init_range=omega_init_range
        )
    if key == "prf":
        return PRFNode(
            channels=channels,
            v_th=v_th,
            alpha_sg=alpha_sg,
            omega_init_range=omega_init_range,
            learnable_vth=learnable_vth,
        )
    if key.startswith("hybrid_"):
        parts = key.split("_")
        p_rf = float(parts[1]) / 100.0
        rf_type = "coupled"
        if len(parts) > 2:
            suffix = "_".join(parts[2:])
            if suffix == "prf":
                rf_type = "prf"
            elif suffix in ("epbrf", "exact_polar_brf", "brf_exact"):
                rf_type = "exact_polar_brf"
        return HybridRFNode(
            channels=channels,
            p_rf=p_rf,
            v_th=v_th,
            v_th_dc=v_th_dc,
            v_th_rf=v_th_rf,
            learnable_vth=learnable_vth,
            alpha_sg=alpha_sg,
            damping_lambda=damping_lambda,
            detach_reset=detach_reset,
            rf_type=rf_type,
        )
    if key in ("rf", "rf_2d"):
        return SpatioTemporalRFNode(
            channels=channels,
            v_th=v_th,
            alpha_sg=alpha_sg,
            spatial_mode="2d",
            damping_lambda=damping_lambda,
            omega_init_range=omega_init_range,
            init_gamma=init_gamma,
            detach_reset=detach_reset,
            learnable_vth=learnable_vth,
        )
    if key == "rf_1d":
        return SpatioTemporalRFNode(
            channels=channels,
            v_th=v_th,
            alpha_sg=alpha_sg,
            spatial_mode="1d",
            damping_lambda=damping_lambda,
            omega_init_range=omega_init_range,
            init_gamma=init_gamma,
            detach_reset=detach_reset,
            learnable_vth=learnable_vth,
        )
    if key == "rf_nospatial":
        return SpatioTemporalRFNode(
            channels=channels,
            v_th=v_th,
            alpha_sg=alpha_sg,
            spatial_mode="none",
            damping_lambda=damping_lambda,
            omega_init_range=omega_init_range,
            init_gamma=init_gamma,
            detach_reset=detach_reset,
            learnable_vth=learnable_vth,
        )
    if key == "rf_w0_frozen":
        return SpatioTemporalRFNode(
            channels=channels,
            v_th=v_th,
            alpha_sg=alpha_sg,
            spatial_mode="none",
            damping_lambda=damping_lambda,
            omega_init_range=omega_init_range,
            init_gamma=init_gamma,
            detach_reset=detach_reset,
            omega_zero_frac=0.5,
            freeze_zero_omega=True,
        )
    if key == "rf_w0_learn":
        return SpatioTemporalRFNode(
            channels=channels,
            v_th=v_th,
            alpha_sg=alpha_sg,
            spatial_mode="none",
            damping_lambda=damping_lambda,
            omega_init_range=omega_init_range,
            init_gamma=init_gamma,
            detach_reset=detach_reset,
            omega_zero_frac=0.5,
            freeze_zero_omega=False,
        )
    raise ValueError(f"Unknown neuron_type: {neuron_type}")


def _configure_terminal_node(term_node: nn.Module, signed_dc: bool, terminal_no_reset: bool) -> None:
    if hasattr(term_node, "signed_dc"):
        term_node.signed_dc = bool(signed_dc)
    if hasattr(term_node, "terminal_no_reset"):
        term_node.terminal_no_reset = bool(terminal_no_reset)
    if hasattr(term_node, "_terminal_no_reset"):
        term_node._terminal_no_reset = bool(terminal_no_reset)


def _aux_mode_for_readout(readout_mode: str) -> Optional[str]:
    if readout_mode == "iq_alphabeta":
        return "alphabeta"
    if readout_mode == "iq_l1":
        return "l1"
    if readout_mode == "iq_envelope":
        return "l2"
    if readout_mode in ("vmem_mean", "vmem_abs_mean"):
        return readout_mode
    return None


class SpikingMLPBlock(nn.Module):
    """Residual 1D spiking block for [T, B, C] sequences."""

    def __init__(
        self,
        dim: int,
        neuron_type: str,
        dropout: float = 0.1,
        scale_input: bool = False,
        damping_lambda: float = 0.5,
        detach_reset: bool = False,
        v_th_dc: Optional[float] = None,
        v_th_rf: Optional[float] = None,
        learnable_vth: bool = False,
    ):
        super().__init__()
        self.fc = nn.Linear(dim, dim, bias=False)
        self.bn = nn.BatchNorm1d(dim)
        self.drop = nn.Dropout(dropout)
        self.node = create_neuron(
            neuron_type,
            dim,
            scale_input=scale_input,
            damping_lambda=damping_lambda,
            detach_reset=detach_reset,
            v_th_dc=v_th_dc,
            v_th_rf=v_th_rf,
            learnable_vth=learnable_vth,
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        T, B, C = x_seq.shape
        out = self.bn(self.fc(self.drop(x_seq).reshape(T * B, C))).reshape(T, B, C)
        return self.node(out + x_seq)


class SpikingSHDNet(nn.Module):
    """
    Residual 1D spiking network supporting readout_mode:
      - 'flatten': [B, num_chunks * hidden_dim]
      - 'mean': O(1) temporal average [B, hidden_dim]
      - 'max': O(1) temporal max pool [B, hidden_dim]
      - 'iq_envelope' / 'iq_alphabeta' / 'iq_l1': O(1) streaming quadrature envelope mean
      - 'vmem_mean' / 'vmem_abs_mean': continuous membrane readout controls
    """

    def __init__(
        self,
        in_channels: int = 140,
        hidden_dim: int = 128,
        num_classes: int = 20,
        depth: int = 3,
        num_chunks: int = 5,
        neuron_type: str = "rf_1d",
        dropout: float = 0.1,
        scale_input: bool = False,
        readout_mode: str = "flatten",
        damping_lambda: float = 0.5,
        detach_reset: bool = False,
        recurrent: bool = False,
        use_readout_bn: bool = True,
        signed_dc: bool = False,
        terminal_no_reset: bool = False,
        v_th_dc: Optional[float] = None,
        v_th_rf: Optional[float] = None,
        learnable_vth: bool = False,
    ):
        super().__init__()
        self.num_chunks = num_chunks
        self.readout_mode = readout_mode.lower().strip()
        self.recurrent = recurrent
        self.use_readout_bn = use_readout_bn
        self.stem_fc = nn.Linear(in_channels, hidden_dim, bias=False)
        self.stem_bn = nn.BatchNorm1d(hidden_dim)
        self.stem_node = create_neuron(
            neuron_type,
            hidden_dim,
            scale_input=scale_input,
            damping_lambda=damping_lambda,
            detach_reset=detach_reset,
            v_th_dc=v_th_dc,
            v_th_rf=v_th_rf,
            learnable_vth=learnable_vth,
        )
        self.rec_fc = nn.Linear(hidden_dim, hidden_dim, bias=False) if recurrent else None
        if self.rec_fc is not None:
            nn.init.orthogonal_(self.rec_fc.weight, gain=0.2)
        self.blocks = nn.ModuleList(
            [
                SpikingMLPBlock(
                    hidden_dim,
                    neuron_type,
                    dropout=dropout,
                    scale_input=scale_input,
                    damping_lambda=damping_lambda,
                    detach_reset=detach_reset,
                    v_th_dc=v_th_dc,
                    v_th_rf=v_th_rf,
                    learnable_vth=learnable_vth,
                )
                for _ in range(depth - 1)
            ]
        )
        term_node = self.blocks[-1].node if len(self.blocks) > 0 else self.stem_node
        _configure_terminal_node(term_node, signed_dc=signed_dc, terminal_no_reset=terminal_no_reset)

        out_dim = hidden_dim * num_chunks if self.readout_mode == "flatten" else hidden_dim
        self.readout_bn = nn.BatchNorm1d(out_dim) if use_readout_bn else None
        self.classifier = nn.Linear(out_dim, num_classes)

    def forward_with_intermediates(
        self, x_seq: torch.Tensor, tap_layers: Tuple[int, ...] = (1, 3)
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        T, B, C_in = x_seq.shape
        taps: Dict[int, torch.Tensor] = {}
        aux_mode = _aux_mode_for_readout(self.readout_mode)
        iq_env = None

        h = self.stem_bn(self.stem_fc(x_seq.reshape(T * B, C_in))).reshape(T, B, -1)
        rw = self.rec_fc.weight if self.rec_fc is not None else None
        if len(self.blocks) == 0 and aux_mode is not None and hasattr(self.stem_node, "_aux_mode"):
            self.stem_node._aux_mode = aux_mode
            h = self.stem_node(h, rec_weight=rw)
            iq_env = self.stem_node._last_aux
            self.stem_node._aux_mode = None
            self.stem_node._last_aux = None
        else:
            h = self.stem_node(h, rec_weight=rw)
        if 1 in tap_layers:
            taps[1] = h

        for idx, block in enumerate(self.blocks, start=2):
            if idx == len(self.blocks) + 1 and aux_mode is not None and hasattr(block.node, "_aux_mode"):
                block.node._aux_mode = aux_mode
                h = block(h)
                iq_env = block.node._last_aux
                block.node._aux_mode = None
                block.node._last_aux = None
            else:
                h = block(h)
            if idx in tap_layers:
                taps[idx] = h

        if aux_mode is not None:
            feat = (iq_env if iq_env is not None else h).mean(dim=0)
        elif self.readout_mode == "mean":
            feat = h.mean(dim=0)
        elif self.readout_mode == "max":
            feat = h.max(dim=0).values
        else:
            chunk_size = T // self.num_chunks
            h_chunks = h[: chunk_size * self.num_chunks].reshape(self.num_chunks, chunk_size, B, -1).mean(dim=1)
            feat = h_chunks.permute(1, 0, 2).reshape(B, -1)
        if self.readout_bn is not None and (feat.shape[0] > 1 or not self.training):
            feat = self.readout_bn(feat)
        return self.classifier(feat), taps

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_intermediates(x_seq, tap_layers=())
        return logits


class SpikingConv1DBlock(nn.Module):
    """Residual temporal 1D-Conv spiking block for [T, B, C] sequences (1D-Conv LIF control)."""

    def __init__(
        self,
        dim: int,
        kernel_size: int = 5,
        neuron_type: str = "lif",
        dropout: float = 0.1,
        scale_input: bool = False,
        damping_lambda: float = 0.5,
        detach_reset: bool = False,
    ):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm1d(dim)
        self.drop = nn.Dropout(dropout)
        self.node = create_neuron(
            neuron_type, dim, scale_input=scale_input, damping_lambda=damping_lambda, detach_reset=detach_reset
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: [T, B, C] -> [B, C, T] for Conv1d
        x_bct = self.drop(x_seq).permute(1, 2, 0).contiguous()
        out = self.bn(self.conv(x_bct)).permute(2, 0, 1).contiguous()
        return self.node(out + x_seq)


class SpikingConv1DNet(nn.Module):
    """
    Temporal 1D-Conv LIF/SNN control for 1D vibration/audio streams (e.g., CWRU cross-load).
    Accepts [T, B, C_in] identically to SpikingSHDNet and is fully profiled by EnergyMeter.
    """

    def __init__(
        self,
        in_channels: int = 1,
        hidden_dim: int = 128,
        num_classes: int = 10,
        depth: int = 3,
        kernel_size: int = 5,
        num_chunks: int = 5,
        neuron_type: str = "lif",
        dropout: float = 0.1,
        scale_input: bool = False,
        readout_mode: str = "mean",
        damping_lambda: float = 0.5,
        detach_reset: bool = False,
        use_readout_bn: bool = True,
        signed_dc: bool = False,
        terminal_no_reset: bool = False,
    ):
        super().__init__()
        self.num_chunks = num_chunks
        self.readout_mode = readout_mode.lower().strip()
        self.stem_conv = nn.Conv1d(in_channels, hidden_dim, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.stem_bn = nn.BatchNorm1d(hidden_dim)
        self.stem_node = create_neuron(
            neuron_type, hidden_dim, scale_input=scale_input, damping_lambda=damping_lambda, detach_reset=detach_reset
        )
        self.blocks = nn.ModuleList(
            [
                SpikingConv1DBlock(
                    hidden_dim,
                    kernel_size=kernel_size,
                    neuron_type=neuron_type,
                    dropout=dropout,
                    scale_input=scale_input,
                    damping_lambda=damping_lambda,
                    detach_reset=detach_reset,
                )
                for _ in range(depth - 1)
            ]
        )
        term_node = self.blocks[-1].node if len(self.blocks) > 0 else self.stem_node
        _configure_terminal_node(term_node, signed_dc=signed_dc, terminal_no_reset=terminal_no_reset)

        out_dim = hidden_dim * num_chunks if self.readout_mode == "flatten" else hidden_dim
        self.readout_bn = nn.BatchNorm1d(out_dim) if use_readout_bn else None
        self.classifier = nn.Linear(out_dim, num_classes)

    def forward_with_intermediates(
        self, x_seq: torch.Tensor, tap_layers: Tuple[int, ...] = (1, 3)
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        T, B, _ = x_seq.shape
        taps: Dict[int, torch.Tensor] = {}
        aux_mode = _aux_mode_for_readout(self.readout_mode)
        iq_env = None

        h = self.stem_bn(self.stem_conv(x_seq.permute(1, 2, 0).contiguous())).permute(2, 0, 1).contiguous()
        if len(self.blocks) == 0 and aux_mode is not None and hasattr(self.stem_node, "_aux_mode"):
            self.stem_node._aux_mode = aux_mode
            h = self.stem_node(h)
            iq_env = self.stem_node._last_aux
            self.stem_node._aux_mode = None
            self.stem_node._last_aux = None
        else:
            h = self.stem_node(h)
        if 1 in tap_layers:
            taps[1] = h

        for idx, block in enumerate(self.blocks, start=2):
            if idx == len(self.blocks) + 1 and aux_mode is not None and hasattr(block.node, "_aux_mode"):
                block.node._aux_mode = aux_mode
                h = block(h)
                iq_env = block.node._last_aux
                block.node._aux_mode = None
                block.node._last_aux = None
            else:
                h = block(h)
            if idx in tap_layers:
                taps[idx] = h

        if aux_mode is not None:
            feat = (iq_env if iq_env is not None else h).mean(dim=0)
        elif self.readout_mode == "mean":
            feat = h.mean(dim=0)
        elif self.readout_mode == "max":
            feat = h.max(dim=0).values
        else:
            chunk_size = T // self.num_chunks
            h_chunks = h[: chunk_size * self.num_chunks].reshape(self.num_chunks, chunk_size, B, -1).mean(dim=1)
            feat = h_chunks.permute(1, 0, 2).reshape(B, -1)
        if self.readout_bn is not None and (feat.shape[0] > 1 or not self.training):
            feat = self.readout_bn(feat)
        return self.classifier(feat), taps

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_intermediates(x_seq, tap_layers=())
        return logits


class SpikingResBlock2D(nn.Module):
    """
    Residual 2D spiking conv block for [T, B, C, H, W] sequences.
    Supports residual_mode:
      - 'pre_node': node(bn(conv(x)) + skip)  [default, exact v1 compatibility]
      - 'sew_add':  node(bn(conv(x))) + skip  [SEW-ResNet control for ResNet skip check]
    """

    def __init__(
        self,
        channels: int,
        neuron_type: str,
        use_maxpool_boost: bool = False,
        scale_input: bool = False,
        omega_init_range: Tuple[float, float] = (-2.5, 2.5),
        init_gamma: float = 0.2,
        damping_lambda: float = 0.5,
        detach_reset: bool = False,
        brf_kwargs: Optional[Dict] = None,
        skip_mode: str = "aligned",
        residual_mode: str = "pre_node",
        v_th_dc: Optional[float] = None,
        v_th_rf: Optional[float] = None,
        learnable_vth: bool = False,
    ):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.use_maxpool_boost = use_maxpool_boost
        self.skip_mode = skip_mode.lower().strip()
        self.residual_mode = residual_mode.lower().strip()
        self.node = create_neuron(
            neuron_type,
            channels,
            scale_input=scale_input,
            omega_init_range=omega_init_range,
            init_gamma=init_gamma,
            damping_lambda=damping_lambda,
            detach_reset=detach_reset,
            brf_kwargs=brf_kwargs,
            v_th_dc=v_th_dc,
            v_th_rf=v_th_rf,
            learnable_vth=learnable_vth,
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        T, B, C, H, W = x_seq.shape
        out = self.bn(self.conv(x_seq.reshape(T * B, C, H, W)))
        if self.use_maxpool_boost:
            out = out + F.max_pool2d(out, kernel_size=3, stride=1, padding=1)
        out = out.reshape(T, B, C, H, W)
        skip = x_seq
        if self.skip_mode == "swapped" and hasattr(self.node, "n_dc") and self.node.n_dc > 0:
            skip = torch.roll(x_seq, shifts=self.node.n_dc, dims=2)
        if self.residual_mode == "sew_add":
            # If terminal quadrature aux is requested, run node on (out + skip) so aux sees full residual stream
            if getattr(self.node, "_aux_mode", None) is not None:
                return self.node(out + skip)
            return self.node(out) + skip
        return self.node(out + skip)


class DeepSpikingResNet(nn.Module):
    """
    2D Deep Spiking ResNet with native support for:
      - 'lif', 'twostate', 'maxpool_lif', 'rf', 'rf_nospatial', 'rf_2stage',
        'brf', 'exact_polar_brf', 'prf', 'hybrid_*', 'hybrid_stage'
      - readout_mode: 'flatten', 'mean', 'iq_envelope', 'iq_alphabeta', 'iq_l1', 'vmem_mean', 'vmem_abs_mean'
      - residual_mode: 'pre_node' (default) or 'sew_add' (SEW-ResNet skip control)
    """

    def __init__(
        self,
        in_channels: int = 2,
        channels: int = 16,
        num_classes: int = 10,
        depth: int = 12,
        timesteps: int = 16,
        neuron_type: str = "rf",
        pool_size: int = 1,
        scale_input: bool = False,
        omega_init_range: Tuple[float, float] = (-2.5, 2.5),
        init_gamma: float = 0.2,
        damping_lambda: float = 0.5,
        detach_reset: bool = False,
        brf_kwargs: Optional[Dict] = None,
        readout_mode: str = "flatten",
        skip_mode: str = "aligned",
        residual_mode: str = "pre_node",
        downsample: bool = False,
        use_readout_bn: bool = True,
        signed_dc: bool = False,
        terminal_no_reset: bool = False,
        v_th_dc: Optional[float] = None,
        v_th_rf: Optional[float] = None,
        learnable_vth: bool = False,
    ):
        super().__init__()
        self.pool_size = pool_size
        self.readout_mode = readout_mode.lower().strip()
        self.residual_mode = residual_mode.lower().strip()
        self.downsample = downsample
        self.ds_blocks = {max(2, depth // 3), max(3, (2 * depth) // 3)} if (downsample and depth >= 4) else set()
        n_key = neuron_type.lower().strip()
        is_maxpool = n_key == "maxformer" or n_key.startswith("maxpool_")
        is_rf_2stage = n_key == "rf_2stage"
        is_hyb_stage = n_key == "hybrid_stage"
        mid_idx = (depth - 1) // 2
        stage1_end = max(1, depth // 3)

        self.stem_conv = nn.Conv2d(in_channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(channels)
        self.stem_use_maxpool = is_maxpool
        stem_type = "rf" if is_rf_2stage else ("hybrid_25" if is_hyb_stage else n_key)
        self.stem_node = create_neuron(
            stem_type,
            channels,
            scale_input=scale_input,
            omega_init_range=omega_init_range,
            init_gamma=init_gamma,
            damping_lambda=damping_lambda,
            detach_reset=detach_reset,
            brf_kwargs=brf_kwargs,
            v_th_dc=v_th_dc,
            v_th_rf=v_th_rf,
            learnable_vth=learnable_vth,
        )

        self.blocks = nn.ModuleList(
            [
                SpikingResBlock2D(
                    channels=channels,
                    neuron_type=(
                        "rf"
                        if (is_rf_2stage and i == mid_idx)
                        else (
                            "rf_nospatial"
                            if is_rf_2stage
                            else (
                                ("hybrid_25" if i + 2 <= stage1_end else "hybrid_50")
                                if is_hyb_stage
                                else n_key
                            )
                        )
                    ),
                    use_maxpool_boost=(is_maxpool and i == mid_idx),
                    scale_input=scale_input,
                    omega_init_range=omega_init_range,
                    init_gamma=init_gamma,
                    damping_lambda=damping_lambda,
                    detach_reset=detach_reset,
                    brf_kwargs=brf_kwargs,
                    skip_mode=skip_mode,
                    residual_mode=self.residual_mode,
                    v_th_dc=v_th_dc,
                    v_th_rf=v_th_rf,
                    learnable_vth=learnable_vth,
                )
                for i in range(depth - 1)
            ]
        )
        term_node = self.blocks[-1].node if len(self.blocks) > 0 else self.stem_node
        _configure_terminal_node(term_node, signed_dc=signed_dc, terminal_no_reset=terminal_no_reset)

        out_dim = (
            channels * timesteps * pool_size * pool_size
            if self.readout_mode == "flatten"
            else channels * pool_size * pool_size
        )
        self.readout_bn = nn.BatchNorm1d(out_dim) if use_readout_bn else None
        self.classifier = nn.Linear(out_dim, num_classes)

    def forward_with_intermediates(
        self, x_seq: torch.Tensor, tap_layers: Tuple[int, ...] = (1, 6, 12)
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        T, B, C_in, H, W = x_seq.shape
        taps: Dict[int, torch.Tensor] = {}
        aux_mode = _aux_mode_for_readout(self.readout_mode)
        aux = None

        stem_out = self.stem_bn(self.stem_conv(x_seq.reshape(T * B, C_in, H, W)))
        if self.stem_use_maxpool:
            stem_out = stem_out + F.max_pool2d(stem_out, kernel_size=3, stride=1, padding=1)
        stem_seq = stem_out.reshape(T, B, -1, H, W)
        if len(self.blocks) == 0 and aux_mode is not None and hasattr(self.stem_node, "_aux_mode"):
            self.stem_node._aux_mode = aux_mode
            h = self.stem_node(stem_seq)
            aux = self.stem_node._last_aux
            self.stem_node._aux_mode = None
            self.stem_node._last_aux = None
        else:
            h = self.stem_node(stem_seq)
        if 1 in tap_layers:
            taps[1] = h

        for idx, block in enumerate(self.blocks, start=2):
            if idx == len(self.blocks) + 1 and aux_mode is not None and hasattr(block.node, "_aux_mode"):
                block.node._aux_mode = aux_mode
                h = block(h)
                aux = block.node._last_aux
                block.node._aux_mode = None
                block.node._last_aux = None
            else:
                h = block(h)
            if idx in self.ds_blocks and h.shape[3] >= 4 and h.shape[4] >= 4:
                C_cur, H_cur, W_cur = h.shape[2], h.shape[3], h.shape[4]
                h = F.avg_pool2d(h.reshape(T * B, C_cur, H_cur, W_cur), kernel_size=2, stride=2).reshape(
                    T, B, C_cur, H_cur // 2, W_cur // 2
                )
            if idx in tap_layers:
                taps[idx] = h

        readout_src = aux if (aux is not None and self.readout_mode != "flatten") else h
        if self.pool_size == 1:
            feat_t = readout_src.mean(dim=(3, 4))
        else:
            C, H_cur, W_cur = readout_src.shape[2], readout_src.shape[3], readout_src.shape[4]
            feat_t = F.adaptive_avg_pool2d(
                readout_src.reshape(T * B, C, H_cur, W_cur), (self.pool_size, self.pool_size)
            ).reshape(T, B, C * self.pool_size * self.pool_size)
        if self.readout_mode == "flatten":
            feat = feat_t.permute(1, 0, 2).reshape(B, -1)
        else:
            feat = feat_t.mean(dim=0)
        if self.readout_bn is not None and (feat.shape[0] > 1 or not self.training):
            feat = self.readout_bn(feat)
        return self.classifier(feat), taps

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_intermediates(x_seq, tap_layers=())
        return logits


# =============================================================================
# Section from src/data.py
# =============================================================================

def load_shd_data(
    data_dir: str = "data/shd",
    cache_path: str = "data/shd_cache_T100_C140.pt",
    speaker_disjoint: bool = True,
    val_speakers: Tuple[int, ...] = (10, 11),
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor], Dict]:
    """Loads SHD binned to (T=100, C=140) with optional speaker-disjoint validation split."""
    if os.path.exists(cache_path):
        blob = torch.load(cache_path, weights_only=True)
        x_tr_all = blob["train_x"].float()
        y_tr_all = blob["train_y"].long()
        x_te = blob["test_x"].float()
        y_te = blob["test_y"].long()
        sp_tr = blob.get("train_speaker", None)
    else:
        import tonic
        import tonic.transforms as tt

        to_frame = tt.ToFrame(sensor_size=tonic.datasets.SHD.sensor_size, n_time_bins=100)
        tr_raw = tonic.datasets.SHD(save_to=data_dir, train=True, transform=to_frame)
        te_raw = tonic.datasets.SHD(save_to=data_dir, train=False, transform=to_frame)

        def bin_ds(ds):
            xs, ys = [], []
            for x, y in ds:
                arr = (x > 0).astype(np.float32).reshape(100, 140, 5).sum(axis=2) > 0
                xs.append(torch.from_numpy(arr.astype(np.uint8)))
                ys.append(int(y))
            return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)

        x_tr_u8, y_tr_all = bin_ds(tr_raw)
        x_te_u8, y_te = bin_ds(te_raw)
        sp_tr = torch.tensor(np.asarray(tr_raw._speaker), dtype=torch.long)
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        torch.save(
            {
                "train_x": x_tr_u8,
                "train_y": y_tr_all,
                "test_x": x_te_u8,
                "test_y": y_te,
                "train_speaker": sp_tr,
            },
            cache_path,
        )
        x_tr_all, x_te = x_tr_u8.float(), x_te_u8.float()

    if sp_tr is None:
        h5_path = os.path.join(data_dir, "SHD", "shd_train.h5")
        if os.path.exists(h5_path):
            import h5py
            with h5py.File(h5_path, "r") as f:
                sp_tr = torch.tensor(f["extra/speaker"][()], dtype=torch.long)

    if speaker_disjoint:
        if sp_tr is None:
            raise RuntimeError("Speaker metadata missing; cannot build speaker-disjoint SHD split.")
        val_mask = torch.zeros(len(y_tr_all), dtype=torch.bool)
        for sp in val_speakers:
            val_mask |= sp_tr == int(sp)
        tr_mask = ~val_mask
        meta = {
            "split_mode": "speaker_disjoint",
            "val_speakers": list(val_speakers),
            "n_train": int(tr_mask.sum().item()),
            "n_val": int(val_mask.sum().item()),
            "n_test": int(len(y_te)),
        }
        return (x_tr_all[tr_mask], y_tr_all[tr_mask]), (x_tr_all[val_mask], y_tr_all[val_mask]), (x_te, y_te), meta

    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(len(x_tr_all), generator=g)
    n_val = int(0.1 * len(x_tr_all))
    meta = {
        "split_mode": "random_10pct",
        "val_speakers": [],
        "n_train": int(len(x_tr_all) - n_val),
        "n_val": int(n_val),
        "n_test": int(len(y_te)),
    }
    return (
        (x_tr_all[perm[n_val:]], y_tr_all[perm[n_val:]]),
        (x_tr_all[perm[:n_val]], y_tr_all[perm[:n_val]]),
        (x_te, y_te),
        meta,
    )


def load_dvs_gesture_data(
    data_dir: str = "data/dvsgesture",
    timesteps: int = 16,
    size: int = 64,
    synthetic_for_test: bool = False,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor], Dict]:
    """Loads 11-class DVS128-Gesture binned to [N, T, 2, size, size] with user-disjoint val split."""
    if synthetic_for_test:
        g = torch.Generator().manual_seed(42)
        x_tr = (torch.rand(24, timesteps, 2, size, size, generator=g) > 0.85).float()
        y_tr = torch.arange(24) % 11
        x_val = (torch.rand(12, timesteps, 2, size, size, generator=g) > 0.85).float()
        y_val = torch.arange(12) % 11
        x_te = (torch.rand(12, timesteps, 2, size, size, generator=g) > 0.85).float()
        y_te = torch.arange(12) % 11
        return (x_tr, y_tr), (x_val, y_val), (x_te, y_te), {"split_mode": "synthetic_test"}

    cache_path = os.path.join(data_dir, f"dvs_gesture_T{timesteps}_{size}x{size}.pt")
    if os.path.exists(cache_path):
        blob = torch.load(cache_path, weights_only=True)
        x_tr_all = blob["train_x"].float()
        y_tr_all = blob["train_y"].long()
        u_tr = blob["train_users"].long()
        x_te = blob["test_x"].float()
        y_te = blob["test_y"].long()
    else:
        raw_dir = os.path.join(data_dir, "DVSGesture")
        if os.path.isdir(raw_dir):
            for fname in os.listdir(raw_dir):
                fpath = os.path.join(raw_dir, fname)
                if os.path.isfile(fpath) and os.path.getsize(fpath) == 0:
                    os.remove(fpath)

        os.makedirs(raw_dir, exist_ok=True)
        zenodo_files = {
            "ibmGestureTrain.tar.gz": "https://zenodo.org/records/8060604/files/ibmGestureTrain.tar.gz?download=1",
            "ibmGestureTest.tar.gz": "https://zenodo.org/records/8060604/files/ibmGestureTest.tar.gz?download=1",
        }
        for fname, url in zenodo_files.items():
            fpath = os.path.join(raw_dir, fname)
            if not os.path.exists(fpath) or os.path.getsize(fpath) == 0:
                import requests
                import time

                tmp_path = fpath + ".tmp"
                print(f"Downloading {fname} from Zenodo...", flush=True)
                with requests.get(url, stream=True, timeout=600) as r:
                    r.raise_for_status()
                    total_b = int(r.headers.get("Content-Length", 0))
                    done_b = 0
                    t0_dl = time.time()
                    last_log = t0_dl
                    with open(tmp_path, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
                                done_b += len(chunk)
                                now = time.time()
                                if now - last_log >= 5.0:
                                    spd = done_b / max(now - t0_dl, 1e-6)
                                    eta = (total_b - done_b) / max(spd, 1e-6) if total_b > 0 else 0.0
                                    print(
                                        f"  {fname}: {done_b/1e6:.1f}/{total_b/1e6:.1f} MB "
                                        f"({spd/1e6:.2f} MB/s, ETA {eta:.0f}s)",
                                        flush=True,
                                    )
                                    last_log = now
                os.replace(tmp_path, fpath)

        import tonic
        import tonic.transforms as tt

        tf = tt.Compose([
            tt.Downsample(spatial_factor=float(size) / 128.0),
            tt.ToFrame(sensor_size=(size, size, 2), n_time_bins=timesteps),
        ])
        tr_raw = tonic.datasets.DVSGesture(save_to=data_dir, train=True, transform=tf)
        te_raw = tonic.datasets.DVSGesture(save_to=data_dir, train=False, transform=tf)

        def bin_ds(ds):
            xs, ys = [], []
            for x, y in ds:
                arr = np.clip(x, 0, 255).astype(np.uint8)
                xs.append(torch.from_numpy(arr))
                ys.append(int(y))
            return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)

        x_tr_u8, y_tr_all = bin_ds(tr_raw)
        x_te_u8, y_te = bin_ds(te_raw)
        u_tr = torch.tensor(tr_raw.users, dtype=torch.long)
        os.makedirs(data_dir, exist_ok=True)
        torch.save(
            {
                "train_x": x_tr_u8,
                "train_y": y_tr_all,
                "train_users": u_tr,
                "test_x": x_te_u8,
                "test_y": y_te,
            },
            cache_path,
        )
        x_tr_all, x_te = x_tr_u8.float(), x_te_u8.float()

    unique_users = sorted(u_tr.unique().tolist())
    val_users = set(unique_users[-3:]) if len(unique_users) >= 6 else set(unique_users[-1:])
    val_mask = torch.tensor([int(u.item()) in val_users for u in u_tr], dtype=torch.bool)
    tr_mask = ~val_mask
    meta = {
        "split_mode": "user_disjoint",
        "val_users": sorted(val_users),
        "n_train": int(tr_mask.sum().item()),
        "n_val": int(val_mask.sum().item()),
        "n_test": int(len(y_te)),
    }
    return (x_tr_all[tr_mask], y_tr_all[tr_mask]), (x_tr_all[val_mask], y_tr_all[val_mask]), (x_te, y_te), meta


def load_mnist_full_t4(data_dir: str = "data/mnist") -> Tuple[TensorDataset, TensorDataset, TensorDataset]:
    """Standard 50k/10k/10k MNIST split normalized for static T=4 evaluation."""
    tr = torchvision.datasets.MNIST(data_dir, train=True, download=True)
    te = torchvision.datasets.MNIST(data_dir, train=False, download=True)
    x_all = ((tr.data.float() / 255.0 - 0.1307) / 0.3081).unsqueeze(1)
    y_all = tr.targets.long()
    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(len(x_all), generator=g)
    x_tr, y_tr = x_all[perm[:50000]], y_all[perm[:50000]]
    x_val, y_val = x_all[perm[50000:]], y_all[perm[50000:]]
    x_te = ((te.data.float() / 255.0 - 0.1307) / 0.3081).unsqueeze(1)
    y_te = te.targets.long()
    return TensorDataset(x_tr, y_tr), TensorDataset(x_val, y_val), TensorDataset(x_te, y_te)


def load_psmnist_data(data_dir: str = "data/mnist") -> Tuple[TensorDataset, TensorDataset, TensorDataset]:
    """Chunked Permuted Sequential MNIST (50k/10k/10k, T=98 steps of 8 pixels)."""
    tr = torchvision.datasets.MNIST(data_dir, train=True, download=True)
    te = torchvision.datasets.MNIST(data_dir, train=False, download=True)
    g = torch.Generator().manual_seed(42)
    pixel_perm = torch.randperm(784, generator=g)

    def to_seq(imgs: torch.Tensor) -> torch.Tensor:
        flat = ((imgs.float() / 255.0 - 0.1307) / 0.3081).reshape(-1, 784)[:, pixel_perm]
        return flat.reshape(-1, 98, 8)

    x_all = to_seq(tr.data)
    y_all = tr.targets.long()
    split_perm = torch.randperm(len(x_all), generator=torch.Generator().manual_seed(42))
    x_tr, y_tr = x_all[split_perm[:50000]], y_all[split_perm[:50000]]
    x_val, y_val = x_all[split_perm[50000:]], y_all[split_perm[50000:]]
    x_te, y_te = to_seq(te.data), te.targets.long()
    return TensorDataset(x_tr, y_tr), TensorDataset(x_val, y_val), TensorDataset(x_te, y_te)


def load_cifar10_t4(data_dir: str = "data/cifar10") -> Tuple[torch.utils.data.Dataset, torch.utils.data.Dataset, torch.utils.data.Dataset]:
    """Standard 45k/5k/10k CIFAR-10 split with RandomCrop+HFlip augmentation on train."""
    os.makedirs(data_dir, exist_ok=True)
    batches_dir = os.path.join(data_dir, "cifar-10-batches-py")
    if not os.path.isdir(batches_dir):
        import requests
        import tarfile

        tgz_path = os.path.join(data_dir, "cifar-10-python.tar.gz")
        url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-10-python.tar.gz"
        tmp = tgz_path + ".tmp"
        print("Downloading & extracting cifar-10-python.tar.gz from GCS mirror...", flush=True)
        with requests.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        os.replace(tmp, tgz_path)
        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extractall(path=data_dir)

    tf_tr = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    tf_te = T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    full_tr = torchvision.datasets.CIFAR10(data_dir, train=True, download=False, transform=tf_tr)
    full_val_base = torchvision.datasets.CIFAR10(data_dir, train=True, download=False, transform=tf_te)
    te_ds = torchvision.datasets.CIFAR10(data_dir, train=False, download=False, transform=tf_te)
    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(len(full_tr), generator=g).tolist()
    return (
        torch.utils.data.Subset(full_tr, perm[:45000]),
        torch.utils.data.Subset(full_val_base, perm[45000:]),
        te_ds,
    )


def load_nmnist_full(
    data_dir: str = "data/nmnist",
    cache_path: str = "data/nmnist_full_T16.pt",
    timesteps: int = 16,
    synthetic_for_test: bool = False,
) -> Tuple[TensorDataset, TensorDataset, TensorDataset]:
    """Full 54k/6k/10k N-MNIST dataset binned to [N, T, 2, 34, 34]."""
    if synthetic_for_test:
        g = torch.Generator().manual_seed(42)
        return (
            TensorDataset((torch.rand(20, timesteps, 2, 34, 34, generator=g) > 0.85).float(), torch.arange(20) % 10),
            TensorDataset((torch.rand(10, timesteps, 2, 34, 34, generator=g) > 0.85).float(), torch.arange(10) % 10),
            TensorDataset((torch.rand(10, timesteps, 2, 34, 34, generator=g) > 0.85).float(), torch.arange(10) % 10),
        )

    if os.path.exists(cache_path):
        blob = torch.load(cache_path, weights_only=True)
        x_tr_all = blob["train_x"].float()
        y_tr_all = blob["train_y"].long()
        x_te = blob["test_x"].float()
        y_te = blob["test_y"].long()
    else:
        import tonic
        import tonic.transforms as tt

        to_frame = tt.ToFrame(sensor_size=tonic.datasets.NMNIST.sensor_size, n_time_bins=timesteps)
        tr_raw = tonic.datasets.NMNIST(save_to=data_dir, train=True, transform=to_frame)
        te_raw = tonic.datasets.NMNIST(save_to=data_dir, train=False, transform=to_frame)

        def bin_ds(ds):
            xs, ys = [], []
            for x, y in ds:
                xs.append(torch.from_numpy((x > 0).astype(np.uint8)))
                ys.append(int(y))
            return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)

        x_tr_u8, y_tr_all = bin_ds(tr_raw)
        x_te_u8, y_te = bin_ds(te_raw)
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        torch.save({"train_x": x_tr_u8, "train_y": y_tr_all, "test_x": x_te_u8, "test_y": y_te}, cache_path)
        x_tr_all, x_te = x_tr_u8.float(), x_te_u8.float()

    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(len(x_tr_all), generator=g)
    n_val = 6000
    return (
        TensorDataset(x_tr_all[perm[n_val:]], y_tr_all[perm[n_val:]]),
        TensorDataset(x_tr_all[perm[:n_val]], y_tr_all[perm[:n_val]]),
        TensorDataset(x_te, y_te),
    )



# Ordered strictly by motor load index: [0 HP, 1 HP, 2 HP, 3 HP]
CWRU_FILES = {
    "Normal": [97, 98, 99, 100],
    "B007": [118, 119, 120, 121],
    "IR007": [105, 106, 107, 108],
    "OR007@6": [130, 131, 132, 133],
    "B014": [185, 186, 187, 188],
    "IR014": [169, 170, 171, 172],
    "OR014@6": [197, 198, 199, 200],
    "B021": [222, 223, 224, 225],
    "IR021": [209, 210, 211, 212],
    "OR021@6": [234, 235, 236, 237],
}


def _load_cwru_mat_signal(data_dir: str, fid: int) -> np.ndarray:
    import urllib.request
    import scipy.io

    os.makedirs(data_dir, exist_ok=True)
    base_url = "https://engineering.case.edu/sites/default/files/{}.mat"
    mat_path = os.path.join(data_dir, f"{fid}.mat")
    if not os.path.exists(mat_path):
        urllib.request.urlretrieve(base_url.format(fid), mat_path)
    mat = scipy.io.loadmat(mat_path)
    key = f"X{fid:03d}_DE_time"
    if key not in mat:
        de_keys = [k for k in mat.keys() if "DE_time" in k]
        if len(de_keys) != 1:
            raise KeyError(f"Ambiguous DE_time keys in {mat_path}: {list(mat.keys())}")
        key = de_keys[0]
    return mat[key].squeeze().astype(np.float32)


def load_cwru_data(
    data_dir: str = "data/cwru",
    timesteps: int = 128,
    cache_path: str = "",
) -> Tuple[TensorDataset, TensorDataset, TensorDataset, Dict]:
    """
    10-class CWRU 12 kHz Drive-End bearing fault dataset (0-3 HP loads pooled).
    Contiguous non-overlapping 70/15/15 temporal block split per .mat file,
    with train-only z-score normalization.
    """
    if not cache_path:
        cache_path = os.path.join(data_dir, f"cwru_T{timesteps}_C1.pt")

    if os.path.exists(cache_path):
        d = torch.load(cache_path, map_location="cpu", weights_only=True)
        return (
            TensorDataset(d["train_x"], d["train_y"]),
            TensorDataset(d["val_x"], d["val_y"]),
            TensorDataset(d["test_x"], d["test_y"]),
            d["meta"],
        )

    tr_x, tr_y, va_x, va_y, te_x, te_y = [], [], [], [], [], []
    for cls_idx, (_, fids) in enumerate(CWRU_FILES.items()):
        for fid in fids:
            arr = _load_cwru_mat_signal(data_dir, fid)
            n = len(arr)
            i1, i2 = int(0.70 * n), int(0.85 * n)
            for seg, xs, ys in (
                (arr[:i1], tr_x, tr_y),
                (arr[i1:i2], va_x, va_y),
                (arr[i2:], te_x, te_y),
            ):
                nw = len(seg) // timesteps
                if nw > 0:
                    xs.append(seg[: nw * timesteps].reshape(nw, timesteps, 1))
                    ys.append(np.full(nw, cls_idx, dtype=np.int64))

    tr_arr = np.concatenate(tr_x, axis=0)
    va_arr = np.concatenate(va_x, axis=0)
    te_arr = np.concatenate(te_x, axis=0)
    mu = float(tr_arr.mean())
    sd = float(tr_arr.std() + 1e-6)

    tr_t = torch.from_numpy((tr_arr - mu) / sd)
    va_t = torch.from_numpy((va_arr - mu) / sd)
    te_t = torch.from_numpy((te_arr - mu) / sd)
    y_tr = torch.from_numpy(np.concatenate(tr_y, axis=0))
    y_va = torch.from_numpy(np.concatenate(va_y, axis=0))
    y_te = torch.from_numpy(np.concatenate(te_y, axis=0))

    meta = {
        "split_mode": "pooled_0_3hp_contiguous",
        "n_train": int(len(tr_t)),
        "n_val": int(len(va_t)),
        "n_test": int(len(te_t)),
        "timesteps": int(timesteps),
        "in_channels": 1,
        "num_classes": 10,
        "train_mean": mu,
        "train_std": sd,
    }
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    torch.save(
        {
            "train_x": tr_t,
            "train_y": y_tr,
            "val_x": va_t,
            "val_y": y_va,
            "test_x": te_t,
            "test_y": y_te,
            "meta": meta,
        },
        cache_path,
    )
    return TensorDataset(tr_t, y_tr), TensorDataset(va_t, y_va), TensorDataset(te_t, y_te), meta


def load_cwru_cross_load_data(
    data_dir: str = "data/cwru",
    timesteps: int = 128,
    train_loads: Sequence[int] = (0, 1, 2),
    test_loads: Sequence[int] = (3,),
    val_frac: float = 0.15,
    cache_path: str = "",
) -> Tuple[TensorDataset, TensorDataset, TensorDataset, Dict]:
    """
    Cross-load CWRU 12 kHz bearing fault benchmark (e.g., train on 0-2 HP, test on unseen 3 HP).
    Uses contiguous (1 - val_frac) / val_frac split on train_loads, 100% unseen test_loads,
    and strictly train-only z-score normalization.
    """
    tr_loads = tuple(int(l) for l in train_loads)
    te_loads = tuple(int(l) for l in test_loads)
    if set(tr_loads) & set(te_loads):
        raise ValueError(f"train_loads {tr_loads} and test_loads {te_loads} must be disjoint.")

    if not cache_path:
        tr_tag = "".join(str(l) for l in tr_loads)
        te_tag = "".join(str(l) for l in te_loads)
        cache_path = os.path.join(data_dir, f"cwru_cross_tr{tr_tag}_te{te_tag}_T{timesteps}_C1.pt")

    if os.path.exists(cache_path):
        d = torch.load(cache_path, map_location="cpu", weights_only=True)
        return (
            TensorDataset(d["train_x"], d["train_y"]),
            TensorDataset(d["val_x"], d["val_y"]),
            TensorDataset(d["test_x"], d["test_y"]),
            d["meta"],
        )

    tr_x, tr_y, va_x, va_y, te_x, te_y = [], [], [], [], [], []
    for cls_idx, (_, fids) in enumerate(CWRU_FILES.items()):
        for load_idx in tr_loads:
            arr = _load_cwru_mat_signal(data_dir, fids[load_idx])
            split = int((1.0 - val_frac) * len(arr))
            for seg, xs, ys in ((arr[:split], tr_x, tr_y), (arr[split:], va_x, va_y)):
                nw = len(seg) // timesteps
                if nw > 0:
                    xs.append(seg[: nw * timesteps].reshape(nw, timesteps, 1))
                    ys.append(np.full(nw, cls_idx, dtype=np.int64))
        for load_idx in te_loads:
            arr = _load_cwru_mat_signal(data_dir, fids[load_idx])
            nw = len(arr) // timesteps
            if nw > 0:
                te_x.append(arr[: nw * timesteps].reshape(nw, timesteps, 1))
                te_y.append(np.full(nw, cls_idx, dtype=np.int64))

    tr_arr = np.concatenate(tr_x, axis=0)
    va_arr = np.concatenate(va_x, axis=0)
    te_arr = np.concatenate(te_x, axis=0)
    mu = float(tr_arr.mean())
    sd = float(tr_arr.std() + 1e-6)

    tr_t = torch.from_numpy((tr_arr - mu) / sd)
    va_t = torch.from_numpy((va_arr - mu) / sd)
    te_t = torch.from_numpy((te_arr - mu) / sd)
    y_tr = torch.from_numpy(np.concatenate(tr_y, axis=0))
    y_va = torch.from_numpy(np.concatenate(va_y, axis=0))
    y_te = torch.from_numpy(np.concatenate(te_y, axis=0))

    meta = {
        "split_mode": "cross_load",
        "train_loads_hp": list(tr_loads),
        "test_loads_hp": list(te_loads),
        "n_train": int(len(tr_t)),
        "n_val": int(len(va_t)),
        "n_test": int(len(te_t)),
        "timesteps": int(timesteps),
        "in_channels": 1,
        "num_classes": 10,
        "train_mean": mu,
        "train_std": sd,
    }
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    torch.save(
        {
            "train_x": tr_t,
            "train_y": y_tr,
            "val_x": va_t,
            "val_y": y_va,
            "test_x": te_t,
            "test_y": y_te,
            "meta": meta,
        },
        cache_path,
    )
    return TensorDataset(tr_t, y_tr), TensorDataset(va_t, y_va), TensorDataset(te_t, y_te), meta
