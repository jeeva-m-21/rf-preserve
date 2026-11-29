"""
Core spiking neuron models for RF-Preserve and capacity-matched controls.

Models:
  - LIFNode: 1st-order discrete-time Leaky Integrate-and-Fire neuron.
  - TwoStateLIFNode: Parameter- and state-matched 2-compartment real LIF control.
  - SpatioTemporalRFNode: 2nd-order complex resonator + 1D/2D Laplacian dendritic pre-filter.
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def _spike_surrogate(x: torch.Tensor, alpha: float) -> torch.Tensor:
    """TorchScript-compatible Heaviside forward with sigmoid surrogate backward."""
    sg = torch.sigmoid(alpha * x)
    return (x >= 0.0).to(x.dtype).detach() + (sg - sg.detach())


@torch.jit.script
def _rf_coupled_loop(
    x_seq: torch.Tensor,
    a_real: torch.Tensor,
    a_imag: torch.Tensor,
    v_th: float,
    alpha_sg: float,
    damping_lambda: float,
    detach_reset: bool,
    envelope_mode: str,
    no_reset: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Always run recurrence in FP32 to avoid FP16 underflow in sqrt(u^2+v^2+1e-6)
    x32 = x_seq.float()
    ar32 = a_real.float()
    ai32 = a_imag.float()
    T, B, C, H, W = x32.shape
    u = torch.zeros(B, C, H, W, device=x32.device, dtype=torch.float32)
    v = torch.zeros(B, C, H, W, device=x32.device, dtype=torch.float32)
    spikes = torch.empty_like(x32)
    envelopes = torch.empty_like(x32)
    for t in range(T):
        u_next = ar32 * u - ai32 * v + x32[t]
        v_next = ar32 * v + ai32 * u
        if envelope_mode == "alphabeta":
            au = u_next.abs()
            av = v_next.abs()
            env = torch.maximum(au, av) + 0.375 * torch.minimum(au, av)
        elif envelope_mode == "l1":
            env = u_next.abs() + v_next.abs()
        else:
            env = torch.sqrt(u_next * u_next + v_next * v_next + 1e-6)
        envelopes[t] = env
        sg = torch.sigmoid(alpha_sg * (u_next - v_th))
        s = (u_next >= v_th).to(torch.float32).detach() + (sg - sg.detach())
        if no_reset:
            u = u_next
            v = v_next
        else:
            s_v = s.detach() if detach_reset else s
            u = u_next - s * v_th
            v = v_next * (1.0 - damping_lambda * s_v)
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


class LIFNode(nn.Module):
    """1st-order discrete-time LIF neuron with learnable decay beta in (0.1, 0.95)."""

    def __init__(
        self,
        channels: int,
        v_th: float = 1.0,
        alpha_sg: float = 4.0,
        init_beta: float = 1.5,
        scale_input: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.v_th = float(v_th)
        self.alpha_sg = float(alpha_sg)
        self.scale_input = scale_input
        self.raw_beta = nn.Parameter(torch.full((1, channels, 1, 1), init_beta))
        self._aux_mode: Optional[str] = None
        self._last_aux: Optional[torch.Tensor] = None

    def forward_with_vmem(
        self, x_seq: torch.Tensor, rec_weight: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (spikes, pre_reset_vmem) for continuous-membrane readout controls."""
        x_seq, orig_dim = _normalize_shape(x_seq)
        T, B, C, H, W = x_seq.shape
        with torch.amp.autocast("cuda", enabled=False):
            x_seq = x_seq.float()
            rw = rec_weight.float() if rec_weight is not None else None
            beta = 0.1 + 0.85 * torch.sigmoid(self.raw_beta.float())

            u = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            s = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            spikes, vmems = [], []
            for t in range(T):
                xt = x_seq[t]
                if rw is not None and t > 0:
                    xt = xt + F.linear(s.reshape(B, C), rw).view(B, C, 1, 1)
                inp = (1.0 - beta) * xt if self.scale_input else xt
                u = beta * u + inp
                vmems.append(u)
                s = _spike_surrogate(u - self.v_th, self.alpha_sg)
                u = u - s * self.v_th
                spikes.append(s)
            return _restore_shape(torch.stack(spikes, dim=0), orig_dim), _restore_shape(
                torch.stack(vmems, dim=0), orig_dim
            )

    def forward(self, x_seq: torch.Tensor, rec_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        spikes, vmems = self.forward_with_vmem(x_seq, rec_weight=rec_weight)
        if self._aux_mode is not None:
            self._last_aux = vmems.abs() if self._aux_mode == "vmem_abs_mean" else vmems
        return spikes


class TwoStateLIFNode(nn.Module):
    """
    Clean capacity-matched 2-compartment real-pole LIF control (3 params/channel, 2 states).
      d[t] = beta1 * d[t-1] + x[t]
      u[t] = beta2 * u[t-1] + w_ds * d[t] + (1 - w_ds) * x[t]
    Reduces smoothly to 1st-order LIF as w_ds -> 0; all eigenvalues remain strictly real.
    """

    def __init__(self, channels: int, v_th: float = 1.0, alpha_sg: float = 4.0, scale_input: bool = False):
        super().__init__()
        self.channels = channels
        self.v_th = float(v_th)
        self.alpha_sg = float(alpha_sg)
        self.scale_input = scale_input
        self.raw_beta1 = nn.Parameter(torch.full((1, channels, 1, 1), 1.5))
        self.raw_beta2 = nn.Parameter(torch.full((1, channels, 1, 1), 1.5))
        self.raw_couple = nn.Parameter(torch.full((1, channels, 1, 1), -2.5))  # w_ds ~ 0.076

    def forward(self, x_seq: torch.Tensor, rec_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        x_seq, orig_dim = _normalize_shape(x_seq)
        T, B, C, H, W = x_seq.shape
        with torch.amp.autocast("cuda", enabled=False):
            x_seq = x_seq.float()
            rw = rec_weight.float() if rec_weight is not None else None
            beta1 = 0.1 + 0.85 * torch.sigmoid(self.raw_beta1.float())
            beta2 = 0.1 + 0.85 * torch.sigmoid(self.raw_beta2.float())
            w_ds = torch.sigmoid(self.raw_couple.float())

            d = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            u = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            s = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            spikes = []
            for t in range(T):
                xt = x_seq[t]
                if rw is not None and t > 0:
                    xt = xt + F.linear(s.reshape(B, C), rw).view(B, C, 1, 1)
                inp = (1.0 - beta1) * xt if self.scale_input else xt
                d = beta1 * d + inp
                u = beta2 * u + w_ds * d + (1.0 - w_ds) * inp
                s = SigmoidSurrogate.apply(u - self.v_th, self.alpha_sg)
                u = u - s * self.v_th
                d = d * (1.0 - 0.5 * s.detach())
                spikes.append(s)
            return _restore_shape(torch.stack(spikes, dim=0), orig_dim)


class SpatioTemporalRFNode(nn.Module):
    """
    RF-Preserve: 2nd-order underdamped complex resonator + vectorized 1D/2D Laplacian pre-filter.
    Supports detached quadrature reset (eliminating off-diagonal Jacobian blowup) and
    I/Q envelope extraction via forward_with_iq().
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
        self._aux_mode: Optional[str] = None
        self._last_aux: Optional[torch.Tensor] = None

    def forward_with_iq(
        self,
        x_seq: torch.Tensor,
        envelope_mode: str = "l2",
        rec_weight: Optional[torch.Tensor] = None,
        no_reset: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (spikes, iq_envelope) supporting 'l2', 'alphabeta' (multiplier-free), and 'l1'."""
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

            rho = 0.1 + 0.85 * torch.sigmoid(self.raw_rho.float())
            omega = math.pi * torch.sigmoid(self.raw_omega.float())
            if self.freeze_zero_omega and self.omega_zero_mask.any():
                omega = torch.where(self.omega_zero_mask, torch.zeros_like(omega), omega)
            a_real = rho * torch.cos(omega)
            a_imag = rho * torch.sin(omega)

            if rw is None:
                spikes, envelopes = _rf_coupled_loop(
                    x_seq,
                    a_real,
                    a_imag,
                    self.v_th,
                    self.alpha_sg,
                    self.damping_lambda,
                    self.detach_reset,
                    envelope_mode,
                    no_reset,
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
                u_next = a_real * u - a_imag * v + xt
                v_next = a_real * v + a_imag * u
                if envelope_mode == "alphabeta":
                    au, av = u_next.abs(), v_next.abs()
                    env = torch.maximum(au, av) + 0.375 * torch.minimum(au, av)
                elif envelope_mode == "l1":
                    env = u_next.abs() + v_next.abs()
                else:
                    env = torch.sqrt(u_next * u_next + v_next * v_next + 1e-6)
                envelopes.append(env)
                s = _spike_surrogate(u_next - self.v_th, self.alpha_sg)
                if no_reset:
                    u, v = u_next, v_next
                else:
                    s_v = s.detach() if self.detach_reset else s
                    u = u_next - s * self.v_th
                    v = v_next * (1.0 - self.damping_lambda * s_v)
                spikes.append(s)
            return _restore_shape(torch.stack(spikes, dim=0), orig_dim), _restore_shape(
                torch.stack(envelopes, dim=0), orig_dim
            )

    def forward(self, x_seq: torch.Tensor, rec_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        env_mode = self._aux_mode if self._aux_mode in ("l2", "alphabeta", "l1") else "l2"
        spikes, envelopes = self.forward_with_iq(x_seq, envelope_mode=env_mode, rec_weight=rec_weight)
        if self._aux_mode is not None:
            self._last_aux = envelopes
        return spikes


class HybridRFNode(nn.Module):
    """
    Hybrid DC-Anchored Filterbank: partitions channels into:
      - n_dc = channels - n_rf real 1st-order LIF channels (DC anchor, 6.4 pJ + 1 SRAM word)
      - n_rf = round(channels * p_rf) complex 2nd-order RF channels (bandpass bank)
    """

    def __init__(
        self,
        channels: int,
        p_rf: float = 0.5,
        v_th: float = 1.0,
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
        self.dc_node = LIFNode(self.n_dc, v_th=v_th, alpha_sg=alpha_sg, scale_input=False) if self.n_dc > 0 else None
        if self.n_rf > 0:
            if self.rf_type == "prf":
                self.rf_node = PRFNode(self.n_rf, v_th=v_th, alpha_sg=alpha_sg)
            else:
                self.rf_node = SpatioTemporalRFNode(
                    self.n_rf,
                    v_th=v_th,
                    alpha_sg=alpha_sg,
                    spatial_mode="none",
                    damping_lambda=damping_lambda,
                    detach_reset=detach_reset,
                )
        else:
            self.rf_node = None
        self._aux_mode: Optional[str] = None
        self._last_aux: Optional[torch.Tensor] = None
        self.signed_dc = bool(signed_dc)
        self.terminal_no_reset = bool(terminal_no_reset)

    def forward_with_iq(self, x_seq: torch.Tensor, envelope_mode: str = "l2") -> Tuple[torch.Tensor, torch.Tensor]:
        if self.n_rf == 0:
            s, v = self.dc_node.forward_with_vmem(x_seq)
            return s, v if self.signed_dc else v.abs()
        if self.n_dc == 0:
            return self.rf_node.forward_with_iq(x_seq, envelope_mode=envelope_mode, no_reset=self.terminal_no_reset)
        x_dc, x_rf = torch.split(x_seq, [self.n_dc, self.n_rf], dim=2)
        s_dc, v_dc = self.dc_node.forward_with_vmem(x_dc)
        s_rf, env_rf = self.rf_node.forward_with_iq(x_rf, envelope_mode=envelope_mode, no_reset=self.terminal_no_reset)
        dc_feat = v_dc if self.signed_dc else v_dc.abs()
        return torch.cat([s_dc, s_rf], dim=2), torch.cat([dc_feat, env_rf], dim=2)

    def forward(self, x_seq: torch.Tensor, rec_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        if rec_weight is not None and self.n_dc > 0 and self.n_rf > 0 and self.rf_type == "coupled":
            x_n, orig_dim = _normalize_shape(x_seq)
            T, B, C, H, W = x_n.shape
            beta = 0.1 + 0.85 * torch.sigmoid(self.dc_node.raw_beta)
            rho = 0.1 + 0.85 * torch.sigmoid(self.rf_node.raw_rho)
            omega = math.pi * torch.sigmoid(self.rf_node.raw_omega)
            a_r, a_i = rho * torch.cos(omega), rho * torch.sin(omega)
            u_dc = torch.zeros(B, self.n_dc, H, W, device=x_n.device, dtype=x_n.dtype)
            u_rf = torch.zeros(B, self.n_rf, H, W, device=x_n.device, dtype=x_n.dtype)
            v_rf = torch.zeros(B, self.n_rf, H, W, device=x_n.device, dtype=x_n.dtype)
            s_prev = torch.zeros(B, C, H, W, device=x_n.device, dtype=x_n.dtype)
            spikes = []
            for t in range(T):
                xt = x_n[t]
                if t > 0:
                    xt = xt + F.linear(s_prev.reshape(B, C), rec_weight).view(B, C, 1, 1)
                x_dc, x_rf = torch.split(xt, [self.n_dc, self.n_rf], dim=1)
                u_dc = beta * u_dc + x_dc
                s_dc = _spike_surrogate(u_dc - self.dc_node.v_th, self.dc_node.alpha_sg)
                u_dc = u_dc - s_dc * self.dc_node.v_th
                u_next = a_r * u_rf - a_i * v_rf + x_rf
                v_next = a_r * v_rf + a_i * u_rf
                s_rf = _spike_surrogate(u_next - self.rf_node.v_th, self.rf_node.alpha_sg)
                s_v = s_rf.detach() if self.rf_node.detach_reset else s_rf
                u_rf = u_next - s_rf * self.rf_node.v_th
                v_rf = v_next * (1.0 - self.rf_node.damping_lambda * s_v)
                s_prev = torch.cat([s_dc, s_rf], dim=1)
                spikes.append(s_prev)
            return _restore_shape(torch.stack(spikes, dim=0), orig_dim)
        if self._aux_mode is not None:
            env_mode = self._aux_mode if self._aux_mode in ("l2", "alphabeta", "l1") else "l2"
            s, aux = self.forward_with_iq(x_seq, envelope_mode=env_mode)
            self._last_aux = aux
            return s
        if self.n_rf == 0:
            return self.dc_node(x_seq, rec_weight=rec_weight)
        if self.n_dc == 0:
            return self.rf_node(x_seq, rec_weight=rec_weight)
        x_dc, x_rf = torch.split(x_seq, [self.n_dc, self.n_rf], dim=2)
        return torch.cat([self.dc_node(x_dc), self.rf_node(x_rf)], dim=2)


class BRFNode(nn.Module):
    """
    Balanced Resonate-and-Fire (BRF) neuron (Higuchi et al., ICML 2024).
    Uses divergence-boundary stability constraint and adaptive refractory threshold q[t]
    to prevent bursty firing and instability in 2nd-order resonators.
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

    def forward(self, x_seq: torch.Tensor, rec_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        x_seq, orig_dim = _normalize_shape(x_seq)
        T, B, C, H, W = x_seq.shape
        with torch.amp.autocast("cuda", enabled=False):
            x_seq = x_seq.float()
            rw = rec_weight.float() if rec_weight is not None else None
            omega = 0.5 + 9.5 * torch.sigmoid(self.raw_omega.float())  # rad/s
            # Divergence boundary: b_offset > 0 keeps Euler step inside stability region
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

            spikes = []
            for t in range(T):
                xt = x_seq[t]
                if rw is not None and t > 0:
                    xt = xt + F.linear(s.reshape(B, C), rw).view(B, C, 1, 1)
                # True Higuchi et al. BRF smooth damping reset: b_t = b - q (clamped inside Euler stability)
                b_t = torch.clamp(b - q, min=b_min)
                u_next = u + self.dt * (b_t * u - omega * v) + xt
                v_next = v + self.dt * (omega * u + b_t * v)
                theta_eff = self.v_th + q
                s = _spike_surrogate(u_next - theta_eff, self.alpha_sg)
                q = q_decay * q + s
                u = u_next
                v = v_next
                spikes.append(s)

            return _restore_shape(torch.stack(spikes, dim=0), orig_dim)


class PRFNode(nn.Module):
    """
    Parallel Resonate-and-Fire (PRF) neuron (Huang et al., 2024).
    Decouples the complex subthreshold recurrence z[t] = lambda * z[t-1] + x[t]
    from spike reset via an independent refractory trace r[t] = beta_r * r[t-1] + s[t] * v_th,
    allowing linear complex evolution while preserving I/Q envelope readout compatibility.
    """

    def __init__(
        self,
        channels: int,
        v_th: float = 1.0,
        alpha_sg: float = 4.0,
        init_rho: float = 1.5,
        omega_init_range: Tuple[float, float] = (-2.5, 2.5),
    ):
        super().__init__()
        self.channels = channels
        self.v_th = float(v_th)
        self.alpha_sg = float(alpha_sg)

        self.raw_rho = nn.Parameter(torch.full((1, channels, 1, 1), init_rho))
        self.raw_omega = nn.Parameter(
            torch.linspace(omega_init_range[0], omega_init_range[1], channels).view(1, channels, 1, 1)
        )
        self.raw_beta_r = nn.Parameter(torch.full((1, channels, 1, 1), 1.0))
        self._aux_mode: Optional[str] = None
        self._last_aux: Optional[torch.Tensor] = None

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
            rho = 0.1 + 0.85 * torch.sigmoid(self.raw_rho.float())
            omega = math.pi * torch.sigmoid(self.raw_omega.float())
            a_real = rho * torch.cos(omega)
            a_imag = rho * torch.sin(omega)
            beta_r = 0.1 + 0.85 * torch.sigmoid(self.raw_beta_r.float())

            u = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            v = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            r = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)
            s = torch.zeros(B, C, H, W, device=x_seq.device, dtype=torch.float32)

            spikes, envelopes = [], []
            for t in range(T):
                xt = x_seq[t]
                if rw is not None and t > 0:
                    xt = xt + F.linear(s.reshape(B, C), rw).view(B, C, 1, 1)
                u_next = a_real * u - a_imag * v + xt
                v_next = a_real * v + a_imag * u
                if envelope_mode == "alphabeta":
                    au, av = u_next.abs(), v_next.abs()
                    env = torch.maximum(au, av) + 0.375 * torch.minimum(au, av)
                elif envelope_mode == "l1":
                    env = u_next.abs() + v_next.abs()
                else:
                    env = torch.sqrt(u_next * u_next + v_next * v_next + 1e-6)
                envelopes.append(env)
                s = _spike_surrogate(u_next - r - self.v_th, self.alpha_sg)
                r = beta_r * r + s * self.v_th
                u, v = u_next, v_next
                spikes.append(s)

            return _restore_shape(torch.stack(spikes, dim=0), orig_dim), _restore_shape(
                torch.stack(envelopes, dim=0), orig_dim
            )

    def forward(self, x_seq: torch.Tensor, rec_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        env_mode = self._aux_mode if self._aux_mode in ("l2", "alphabeta", "l1") else "l2"
        spikes, envelopes = self.forward_with_iq(x_seq, envelope_mode=env_mode, rec_weight=rec_weight)
        if self._aux_mode is not None:
            self._last_aux = envelopes
        return spikes
