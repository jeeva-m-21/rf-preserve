"""Unit and mechanism verification tests for src/."""

import torch
import pytest

from src.neurons import (
    LIFNode,
    TwoStateLIFNode,
    SpatioTemporalRFNode,
    BRFNode,
    spatial_laplacian_2d,
    channel_laplacian_1d,
)
from src.spectral import compute_temporal_power_spectrum, compute_spatial_power_spectrum, compute_band_energies
from src.models import SpikingSHDNet, DeepSpikingResNet
from src.energy import EnergyMeter


@pytest.mark.parametrize("node_cls", [LIFNode, TwoStateLIFNode, BRFNode, SpatioTemporalRFNode])
@pytest.mark.parametrize("shape", [(6, 2, 8), (6, 2, 8, 8, 8)])
def test_neuron_shapes_binary_and_grad(node_cls, shape):
    torch.manual_seed(0)
    node = node_cls(channels=shape[2])
    x = (torch.randn(*shape) * 2.0).requires_grad_(True)
    spikes = node(x)
    assert spikes.shape == x.shape
    assert all(v in (0.0, 1.0) for v in torch.unique(spikes.detach()).tolist())
    spikes.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum().item() > 0.0


def test_capacity_parity_and_gamma_bound():
    twostate = TwoStateLIFNode(channels=16)
    rf_2d = SpatioTemporalRFNode(channels=16, spatial_mode="2d")
    rf_1d = SpatioTemporalRFNode(channels=16, spatial_mode="1d")
    assert sum(p.numel() for p in twostate.parameters()) == 48
    assert sum(p.numel() for p in rf_2d.parameters()) == 48
    assert sum(p.numel() for p in rf_1d.parameters()) == 48
    g = torch.sigmoid(rf_2d.raw_gamma)
    assert torch.all((g > 0.0) & (g < 1.0))


def test_laplacian_dc_invariance_and_nyquist_boost():
    gamma = torch.full((1, 8, 1, 1), 0.5)
    dc_2d = torch.ones(2, 8, 8, 8)
    assert torch.allclose(spatial_laplacian_2d(dc_2d, gamma), dc_2d, atol=1e-6)

    dc_1d = torch.ones(2, 8, 1, 1)
    assert torch.allclose(channel_laplacian_1d(dc_1d, gamma), dc_1d, atol=1e-6)

    idx = torch.arange(8)
    checker_2d = ((-1.0) ** (idx[:, None] + idx[None, :])).view(1, 1, 8, 8).expand(2, 8, 8, 8)
    assert spatial_laplacian_2d(checker_2d, gamma).abs().mean() > checker_2d.abs().mean()

    alt_1d = ((-1.0) ** idx).view(1, 8, 1, 1).expand(2, 8, 1, 1)
    assert channel_laplacian_1d(alt_1d, gamma).abs().mean() > alt_1d.abs().mean()


def test_spectral_dc_removal_and_nyquist():
    T, B, C, H, W = 16, 2, 4, 8, 8
    # Different DC offsets should yield identical DC-removed spectrum
    dc_low = torch.ones(T, B, C, H, W) * 0.1
    dc_high = torch.ones(T, B, C, H, W) * 0.9
    _, p_low = compute_temporal_power_spectrum(dc_low, remove_dc=True)
    _, p_high = compute_temporal_power_spectrum(dc_high, remove_dc=True)
    assert torch.allclose(torch.tensor(p_low), torch.tensor(p_high), atol=1e-10)

    idx = torch.arange(8)
    checker = ((-1.0) ** (idx[:, None] + idx[None, :])).view(1, 1, 1, 8, 8).expand(T, B, C, 8, 8)
    f_n, p_n = compute_spatial_power_spectrum(checker, num_bins=8, remove_dc=True)
    assert compute_band_energies(f_n, p_n)["E_high"] > compute_band_energies(f_n, p_n)["E_low"] * 1e3


@pytest.mark.parametrize("neuron_type", ["lif", "twostate", "rf_nospatial", "rf_1d"])
def test_shd_net_forward_backward(neuron_type):
    model = SpikingSHDNet(in_channels=140, hidden_dim=32, num_classes=20, depth=3, num_chunks=5, neuron_type=neuron_type)
    x = torch.randn(20, 2, 140, requires_grad=True)
    logits, taps = model.forward_with_intermediates(x, tap_layers=(1, 3))
    assert logits.shape == (2, 20)
    assert set(taps.keys()) == {1, 3}
    logits.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.parametrize("neuron_type", ["lif", "twostate", "brf", "maxpool_lif", "rf_nospatial", "rf_2stage", "rf"])
def test_deep_resnet_native_variants(neuron_type):
    model = DeepSpikingResNet(in_channels=2, channels=8, num_classes=10, depth=8, timesteps=4, neuron_type=neuron_type, pool_size=2)
    x = torch.randn(4, 2, 2, 8, 8, requires_grad=True)
    logits, taps = model.forward_with_intermediates(x, tap_layers=(1, 8))
    assert logits.shape == (2, 10)
    assert set(taps.keys()) == {1, 8}
    logits.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_energy_meter_accounts_for_dendritic_and_somatic():
    m_nosp = DeepSpikingResNet(in_channels=2, channels=8, num_classes=8, depth=4, timesteps=4, neuron_type="rf_nospatial")
    m_2st = DeepSpikingResNet(in_channels=2, channels=8, num_classes=8, depth=4, timesteps=4, neuron_type="rf_2stage")
    x = torch.randn(4, 2, 2, 8, 8)
    e_nosp = EnergyMeter(m_nosp).measure(x)
    e_2st = EnergyMeter(m_2st).measure(x)
    assert e_nosp["dendritic_uj"] == 0.0
    assert e_2st["dendritic_uj"] > 0.0
    assert e_nosp["compute_uj"] > 0.0 and e_nosp["sram_uj"] > 0.0 and e_nosp["eer_total"] > 0.0


def test_iq_envelope_readout_o1_params_and_shift_invariance():
    m_flat = SpikingSHDNet(in_channels=16, hidden_dim=32, num_classes=10, depth=3, num_chunks=20, neuron_type="rf_nospatial", readout_mode="flatten")
    m_iq = SpikingSHDNet(in_channels=16, hidden_dim=32, num_classes=10, depth=3, num_chunks=20, neuron_type="rf_nospatial", readout_mode="iq_envelope")
    assert m_iq.classifier.in_features == 32
    assert m_flat.classifier.in_features == 32 * 20
    x = torch.randn(20, 2, 16, requires_grad=True)
    logits = m_iq(x)
    assert logits.shape == (2, 10)
    logits.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_hybrid_rf_energy_and_grad():
    m_lif = DeepSpikingResNet(in_channels=2, channels=8, num_classes=8, depth=4, timesteps=4, neuron_type="lif")
    m_hyb = DeepSpikingResNet(in_channels=2, channels=8, num_classes=8, depth=4, timesteps=4, neuron_type="hybrid_50")
    m_rf = DeepSpikingResNet(in_channels=2, channels=8, num_classes=8, depth=4, timesteps=4, neuron_type="rf_nospatial")
    x = torch.randn(4, 2, 2, 8, 8, requires_grad=True)
    m_hyb(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    e_lif = EnergyMeter(m_lif).measure(x.detach())
    e_hyb = EnergyMeter(m_hyb).measure(x.detach())
    e_rf = EnergyMeter(m_rf).measure(x.detach())
    assert e_lif["sram_uj"] < e_hyb["sram_uj"] < e_rf["sram_uj"]


def test_lif_abs_vmem_readout():
    m = SpikingSHDNet(in_channels=16, hidden_dim=32, num_classes=10, depth=3, neuron_type="lif", readout_mode="vmem_abs_mean")
    x = torch.randn(10, 2, 16, requires_grad=True)
    logits = m(x)
    assert logits.shape == (2, 10)
    assert m.classifier.in_features == 32
    logits.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_prf_node_shape_and_grad():
    from src.neurons import PRFNode
    node = PRFNode(channels=8)
    x = (torch.randn(8, 2, 8) * 2.0).requires_grad_(True)
    spikes, env = node.forward_with_iq(x, envelope_mode="alphabeta")
    assert spikes.shape == x.shape and env.shape == x.shape
    assert all(v in (0.0, 1.0) for v in torch.unique(spikes.detach()).tolist())
    (spikes.mean() + env.mean()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum().item() > 0.0


def test_dvs_gesture_dataloader():
    from src.data import load_dvs_gesture_data
    (x_tr, y_tr), (x_val, y_val), (x_te, y_te), meta = load_dvs_gesture_data(timesteps=16, size=64, synthetic_for_test=True)
    assert x_tr.shape[1:] == (16, 2, 64, 64)
    assert int(y_tr.min()) >= 0 and int(y_tr.max()) <= 10
    assert meta["split_mode"] == "synthetic_test"


def test_lambda_parameterization():
    x = torch.ones(8, 2, 4) * 0.8
    torch.manual_seed(0)
    n0 = SpatioTemporalRFNode(channels=4, spatial_mode="none", damping_lambda=0.0)
    n1 = SpatioTemporalRFNode(channels=4, spatial_mode="none", damping_lambda=1.0)
    n1.load_state_dict(n0.state_dict())
    s0 = n0(x)
    s1 = n1(x)
    assert s0.shape == x.shape and s1.shape == x.shape
    assert not torch.allclose(s0, s1)


def test_omega_zero_rf_equals_lif():
    from src.neurons import LIFNode
    rf = SpatioTemporalRFNode(channels=4, spatial_mode="none", omega_zero_frac=1.0, freeze_zero_omega=True)
    lif = LIFNode(channels=4)
    with torch.no_grad():
        lif.raw_beta.copy_(rf.raw_rho)
    x = torch.ones(6, 2, 4) * 0.2  # strictly subthreshold
    _, env_rf = rf.forward_with_iq(x, envelope_mode="l2")
    _, v_lif = lif.forward_with_vmem(x)
    assert torch.allclose(env_rf, v_lif.abs(), atol=1e-4)


def test_detached_reset_gradient():
    torch.manual_seed(0)
    x1 = (torch.randn(16, 2, 8) * 1.5).requires_grad_(True)
    x2 = x1.detach().clone().requires_grad_(True)
    m_c = SpatioTemporalRFNode(channels=8, spatial_mode="none", detach_reset=False)
    m_d = SpatioTemporalRFNode(channels=8, spatial_mode="none", detach_reset=True)
    m_d.load_state_dict(m_c.state_dict())
    m_c(x1).sum().backward()
    m_d(x2).sum().backward()
    assert torch.isfinite(x1.grad).all() and torch.isfinite(x2.grad).all()
    assert x2.grad.norm().item() > 0.0
    assert not torch.allclose(x1.grad, x2.grad)


def test_colab_suite_v2_sanity():
    import subprocess
    import sys
    res = subprocess.run(
        [
            sys.executable,
            "scripts/colab_gpu_suite_v2.py",
            "--sanity",
            "--offline-sanity",
            "--tasks",
            "lif_abs_vmem_shd",
            "lambda_sweep",
            "hybrid50_retention",
            "hybrid50_psmnist",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Running v2 tasks=" in res.stdout


def test_resume_on_crash_json(tmp_path, monkeypatch):
    import json
    from scripts import colab_gpu_suite_v2 as v2

    monkeypatch.chdir(tmp_path)
    v2.save_json("lambda_sweep", {"0.00": {"runs": [{"seed": 42}, {"seed": 43}, {"seed": 44}]}})
    loaded = v2.load_json("lambda_sweep")
    assert "0.00" in loaded and len(loaded["0.00"]["runs"]) == 3
