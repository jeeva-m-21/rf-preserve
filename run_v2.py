"""RF-Preserve v2 Unified Experiment Runner (Phases 1-3, ddof=1, checkpointed, auto-resume)."""

import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import rf_preserve as rp


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

STATE_WORDS_ANALYTICAL = {
    "lif_mean": 1.0,
    "lif_vmem": 1.0,
    "twostate": 2.0,
    "conv1d_lif_128": 1.0,
    "conv1d_lif_64": 1.0,
    "brf": 3.0,
    "exact_polar_brf": 3.0,
    "prf": 3.0,
    "rf_nospatial": 2.0,
    "hybrid_25": 1.25,
    "hybrid_50": 1.5,
    "hybrid_25_prf": 1.5,
    "hybrid_50_prf": 2.0,
    "hybrid_50_prf_64": 2.0,
    "prf_64": 3.0,
    "hybrid_50_absdc": 1.5,
    "hybrid_75": 1.75,
    "hybrid_75_prf": 2.5,
    "rf_w0_frozen": 2.0,
    "rf_w0_learn": 2.0,
    "1d_cnn_ann": 0.0,
}


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def temporal_shift(x: torch.Tensor, shift: int) -> torch.Tensor:
    if shift <= 0:
        return x
    out = torch.zeros_like(x)
    out[shift:] = x[:-shift]
    return out


class CWRU1DCNN(nn.Module):
    """Dense 1D-CNN ANN baseline for CWRU (~92.4k params), matching v1 EnergyMeter conventions."""

    def __init__(self, in_channels: int = 1, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        x = x_seq.permute(1, 2, 0).contiguous()  # [B, C, T]
        feat = self.net(x).squeeze(-1)
        return self.classifier(feat)


def measure_ann_cnn_energy(model: CWRU1DCNN, x_sample: torch.Tensor) -> Dict[str, float]:
    model.eval()
    total_macs = 0
    hooks = []

    def hook_fn(m, inp, out):
        nonlocal total_macs
        if isinstance(m, nn.Conv1d):
            l_out = out.shape[-1]
            k = m.kernel_size[0]
            total_macs += int(k * m.in_channels * m.out_channels * l_out)
        elif isinstance(m, nn.Linear):
            total_macs += int(m.in_features * m.out_features)

    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            hooks.append(m.register_forward_hook(hook_fn))
    with torch.no_grad():
        _ = model(x_sample[:, :1])
    for h in hooks:
        h.remove()

    e_cs = total_macs * rp.E_MAC_PJ * 1e-6
    e_w32 = e_cs + total_macs * 5.0 * 1e-6
    e_w8 = e_cs + total_macs * 1.25 * 1e-6
    return {
        "total_uj": e_cs,
        "total_with_weight_sram_uj": e_w32,
        "total_with_weight_sram_8_uj": e_w8,
        "param_sram_uj": 0.0,
        "fr_dc": 0.0,
        "fr_rf": 0.0,
        "mean_fr": 0.0,
        "synaptic_uj": e_cs,
        "somatic_uj": 0.0,
        "sram_uj": 0.0,
        "readout_uj": 0.0,
        "ann_equiv_uj": e_cs,
        "eer_total": 1.0,
    }


@torch.no_grad()
def evaluate(model: nn.Module, x_all: torch.Tensor, y_all: torch.Tensor, batch_size: int = 512, is_2d: bool = False, shift: int = 0) -> float:
    model.eval()
    correct, total = 0, 0
    n = len(x_all)
    for i in range(0, n, batch_size):
        xb = x_all[i : i + batch_size].to(DEVICE, non_blocking=True).float()
        yb = y_all[i : i + batch_size].to(DEVICE, non_blocking=True)
        x_seq = xb.permute(1, 0, 2, 3, 4).contiguous() if is_2d else xb.permute(1, 0, 2).contiguous()
        if shift > 0:
            x_seq = temporal_shift(x_seq, shift)
        if DEVICE.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x_seq)
        else:
            logits = model(x_seq)
        preds = logits.argmax(dim=-1)
        correct += int((preds == yb).sum().item())
        total += int(yb.numel())
    return 100.0 * correct / max(total, 1)


def _data_cache():
    cache = {}

    def get(key: str):
        if key not in cache:
            if key == "cwru_in":
                cache[key] = rp.load_cwru_data(timesteps=128)
            elif key == "cwru_cross":
                cache[key] = rp.load_cwru_cross_load_data(timesteps=128, train_loads=(0, 1, 2), test_loads=(3,))
            elif key == "shd":
                cache[key] = rp.load_shd_data(speaker_disjoint=True)
            elif key == "psmnist":
                tr, va, te = rp.load_psmnist_data()
                cache[key] = (tr, va, te, {"split_mode": "50k/10k/10k"})
            elif key == "dvs":
                (xtr, ytr), (xva, yva), (xte, yte), meta = rp.load_dvs_gesture_data(timesteps=16, size=64)
                cache[key] = (TensorDataset(xtr, ytr), TensorDataset(xva, yva), TensorDataset(xte, yte), meta)
            elif key == "nmnist":
                tr, va, te = rp.load_nmnist_full(timesteps=16)
                cache[key] = (tr, va, te, {"split_mode": "54k/6k/10k"})
            else:
                raise ValueError(f"Unknown dataset key: {key}")
        return cache[key]

    return get


_DATA = _data_cache()


def build_model(exp: str, variant: str) -> Tuple[nn.Module, Dict]:
    """Returns (model, train_cfg) for any (exp, variant)."""
    if exp in ("cwru_in", "cwru_cross"):
        cfg = dict(is_2d=False, batch_size=512, epochs=50, lr=3e-3, shifts=(0, 16), fr_reg=0.1, target_fr=0.15, depth=3)
        if variant == "1d_cnn_ann":
            cfg["fr_reg"] = 0.0
            return CWRU1DCNN(1, 10), cfg
        if variant == "conv1d_lif_128":
            return rp.SpikingConv1DNet(1, 128, 10, depth=3, kernel_size=5, neuron_type="lif", readout_mode="vmem_mean", terminal_no_reset=True), cfg
        if variant == "conv1d_lif_64":
            return rp.SpikingConv1DNet(1, 64, 10, depth=3, kernel_size=5, neuron_type="lif", readout_mode="vmem_mean", terminal_no_reset=True), cfg
        if variant == "hybrid_50_prf_64":
            return rp.SpikingSHDNet(
                1, 64, 10, depth=3, neuron_type="hybrid_50_prf", readout_mode="iq_alphabeta",
                signed_dc=True, terminal_no_reset=True, v_th_dc=1.25,
            ), cfg
        if variant == "prf_64":
            return rp.SpikingSHDNet(
                1, 64, 10, depth=3, neuron_type="prf", readout_mode="iq_alphabeta",
                signed_dc=True, terminal_no_reset=True,
            ), cfg

        # Phase 2 readout ablations on cwru_cross
        signed_dc, term_no_rst = True, True
        if "__" in variant:
            nt, ab_mode = variant.split("__")
            ro = "flatten" if ab_mode == "flatten" else ("iq_envelope" if ab_mode == "iq_envelope" else "iq_alphabeta")
            if ab_mode == "no_signed_dc":
                signed_dc = False
            elif ab_mode == "with_reset":
                term_no_rst = False
        else:
            ro = "mean" if variant in ("lif_mean", "twostate") else ("vmem_mean" if variant == "lif_vmem" else "iq_alphabeta")
            nt = "lif" if variant in ("lif_mean", "lif_vmem") else variant

        is_hyb = nt.startswith("hybrid_")
        m = rp.SpikingSHDNet(
            1, 128, 10, depth=3, neuron_type=nt, readout_mode=ro,
            signed_dc=signed_dc, terminal_no_reset=term_no_rst,
            v_th_dc=(1.25 if is_hyb else 1.0),
        )
        return m, cfg

    if exp in ("shd", "shd_d2"):
        depth = 2 if exp == "shd_d2" else 3
        lr = 2e-3 if exp == "shd_d2" else 4e-3
        cfg = dict(is_2d=False, batch_size=128, epochs=100, lr=lr, shifts=(0, 8), fr_reg=(0.05 if exp == "shd_d2" else 0.1), target_fr=0.15, depth=depth)
        if variant == "hybrid_50_prf_v1_fr0":
            nt, ro, vth_dc = "hybrid_50_prf", "iq_alphabeta", 1.0
            cfg["fr_reg"] = 0.0
        elif variant == "hybrid_50_prf_v1_fr005":
            nt, ro, vth_dc = "hybrid_50_prf", "iq_alphabeta", 1.0
            cfg["fr_reg"] = 0.05
        elif variant == "prf_fr0":
            nt, ro, vth_dc = "prf", "iq_alphabeta", 1.0
            cfg["fr_reg"] = 0.0
        elif variant == "hybrid_75_prf_v1_fr0":
            nt, ro, vth_dc = "hybrid_75_prf", "iq_alphabeta", 1.0
            cfg["fr_reg"] = 0.0
        else:
            ro = "mean" if variant == "twostate" else ("vmem_mean" if variant == "lif_vmem" else "iq_alphabeta")
            nt = "lif" if variant == "lif_vmem" else variant
            vth_dc = 1.0 if exp == "shd_d2" else (1.25 if variant.startswith("hybrid_") else 1.0)
        m = rp.SpikingSHDNet(
            140, 256, 20, depth=depth, recurrent=True, dropout=0.25, neuron_type=nt, readout_mode=ro,
            signed_dc=True, terminal_no_reset=True, v_th_dc=vth_dc,
        )
        return m, cfg

    if exp == "psmnist":
        cfg = dict(is_2d=False, batch_size=256, epochs=15, lr=2e-3, shifts=(0, 8), fr_reg=0.0, target_fr=0.15, depth=2)
        signed_dc = variant != "hybrid_50_absdc"
        ro = "mean" if variant == "twostate" else ("vmem_mean" if variant == "lif_vmem" else "iq_alphabeta")
        nt = "lif" if variant == "lif_vmem" else ("hybrid_50" if variant == "hybrid_50_absdc" else variant)
        m = rp.SpikingSHDNet(
            8, 64, 10, depth=2, recurrent=False, neuron_type=nt, readout_mode=ro,
            signed_dc=signed_dc, terminal_no_reset=True,
        )
        return m, cfg

    if exp in ("dvs_d4", "dvs_d12", "dvs_sew_d12"):
        depth = 4 if exp == "dvs_d4" else 12
        res_mode = "sew_add" if exp == "dvs_sew_d12" else "pre_node"
        cfg = dict(is_2d=True, batch_size=32, epochs=80, lr=2e-3, shifts=(0, 2, 4), fr_reg=0.0, target_fr=0.15, depth=depth)
        ro = "vmem_mean" if variant in ("lif_vmem", "twostate") else "iq_alphabeta"
        nt = "lif" if variant == "lif_vmem" else variant
        is_hyb = variant.startswith("hybrid_")
        m = rp.DeepSpikingResNet(
            2, 32, 11, depth=depth, timesteps=16, neuron_type=nt,
            pool_size=1, downsample=True, readout_mode=ro, residual_mode=res_mode,
            signed_dc=True, terminal_no_reset=True,
            v_th_dc=(1.25 if is_hyb else 1.0),
        )
        return m, cfg

    if exp == "nmnist_shift":
        # Variant format: "<nt>__<ro>" e.g. "hybrid_50__iq_alphabeta" or "hybrid_50__flatten"
        nt, ro = variant.split("__")
        cfg = dict(is_2d=True, batch_size=128, epochs=10, lr=3e-3, shifts=(0, 4), fr_reg=0.0, target_fr=0.15, depth=8)
        m = rp.DeepSpikingResNet(
            2, 32, 10, depth=8, timesteps=16, neuron_type=nt,
            pool_size=2, downsample=True, readout_mode=ro,
            signed_dc=True, terminal_no_reset=True,
        )
        return m, cfg

    raise ValueError(f"Unknown exp={exp}, variant={variant}")


def get_phase_jobs(phase: str) -> List[Tuple[str, str, int]]:
    seeds_5 = [42, 43, 44, 45, 46]
    seeds_3 = [42, 43, 44]
    jobs: List[Tuple[str, str, int]] = []
    if phase == "shd_check":
        for v in ["hybrid_50_prf_v1_fr0", "hybrid_50_prf_v1_fr005", "prf_fr0", "hybrid_75_prf_v1_fr0"]:
            jobs.append(("shd_d2", v, 42))
        return jobs

    if phase == "seed42_all":
        # Complete Seed-42 manifest (excluding obsolete shd depth=3; includes shd_d2 + seed42_fix)
        for v in ["brf", "exact_polar_brf", "prf", "hybrid_50_prf", "hybrid_25_prf", "hybrid_50_prf_64", "prf_64"]:
            jobs.append(("cwru_in", v, 42))
        for v in ["lif_mean", "twostate", "conv1d_lif_128", "conv1d_lif_64", "exact_polar_brf", "prf", "hybrid_50_prf", "hybrid_25_prf", "hybrid_50_prf_64", "prf_64"]:
            jobs.append(("cwru_cross", v, 42))
        for v in ["lif_vmem", "twostate", "brf", "exact_polar_brf", "prf", "hybrid_50_prf"]:
            jobs.append(("shd_d2", v, 42))
        for v in ["lif_mean", "twostate", "exact_polar_brf", "rf_nospatial", "hybrid_50", "hybrid_25", "hybrid_50_absdc", "hybrid_50_prf"]:
            jobs.append(("psmnist", v, 42))
        for v in ["lif_vmem", "twostate", "rf_nospatial", "exact_polar_brf", "hybrid_50", "hybrid_25"]:
            jobs.append(("dvs_d4", v, 42))
        for v in ["lif_vmem", "rf_nospatial", "exact_polar_brf", "hybrid_50"]:
            jobs.append(("dvs_d12", v, 42))
            jobs.append(("dvs_sew_d12", v, 42))
        for nt in ["lif", "rf_nospatial", "hybrid_50"]:
            jobs.append(("nmnist_shift", f"{nt}__iq_alphabeta", 42))
        return jobs

    if phase == "seed42_fix":
        for v in ["lif_vmem", "twostate", "brf", "exact_polar_brf", "prf", "hybrid_50_prf"]:
            jobs.append(("shd_d2", v, 42))
        jobs.append(("psmnist", "hybrid_50_absdc", 42))
        jobs.append(("psmnist", "hybrid_50_prf", 42))
        jobs.append(("cwru_in", "prf_64", 42))
        jobs.append(("cwru_cross", "prf_64", 42))
        return jobs

    if phase == "seed42":
        # Exact 44-run Seed-42 preview manifest
        for v in ["brf", "exact_polar_brf", "prf", "hybrid_50_prf", "hybrid_25_prf", "hybrid_50_prf_64"]:
            jobs.append(("cwru_in", v, 42))
        for v in ["lif_mean", "twostate", "conv1d_lif_128", "conv1d_lif_64", "exact_polar_brf", "prf", "hybrid_50_prf", "hybrid_25_prf", "hybrid_50_prf_64"]:
            jobs.append(("cwru_cross", v, 42))
        for v in ["lif_vmem", "twostate", "brf", "exact_polar_brf", "prf", "hybrid_50_prf"]:
            jobs.append(("shd", v, 42))
        for v in ["lif_mean", "twostate", "exact_polar_brf", "rf_nospatial", "hybrid_50", "hybrid_25"]:
            jobs.append(("psmnist", v, 42))
        for v in ["lif_vmem", "twostate", "rf_nospatial", "exact_polar_brf", "hybrid_50", "hybrid_25"]:
            jobs.append(("dvs_d4", v, 42))
        for v in ["lif_vmem", "rf_nospatial", "exact_polar_brf", "hybrid_50"]:
            jobs.append(("dvs_d12", v, 42))
            jobs.append(("dvs_sew_d12", v, 42))
        for nt in ["lif", "rf_nospatial", "hybrid_50"]:
            jobs.append(("nmnist_shift", f"{nt}__iq_alphabeta", 42))
        return jobs

    if phase in ("phase1", "all"):
        # cwru_in: 3 seeds (25 runs already on Volume for lif/twostate/conv1d; skips automatically)
        cwru_in_vars = [
            "lif_mean", "lif_vmem", "twostate", "conv1d_lif_128", "conv1d_lif_64",
            "brf", "exact_polar_brf", "prf", "hybrid_50_prf", "hybrid_50_prf_64", "1d_cnn_ann",
        ]
        for v in cwru_in_vars:
            for s in seeds_3:
                jobs.append(("cwru_in", v, s))

        # cwru_cross: 5 seeds (flagship unseen-load table)
        cwru_cross_vars = [
            "lif_vmem", "twostate", "conv1d_lif_64", "conv1d_lif_128",
            "exact_polar_brf", "prf", "hybrid_50_prf", "hybrid_50_prf_64", "hybrid_25_prf", "1d_cnn_ann",
        ]
        for v in cwru_cross_vars:
            for s in seeds_5:
                jobs.append(("cwru_cross", v, s))

        # shd: 5 seeds
        for v in ["lif_vmem", "twostate", "brf", "exact_polar_brf", "prf", "hybrid_50_prf"]:
            for s in seeds_5:
                jobs.append(("shd", v, s))

        # psmnist: 3 seeds
        for v in ["lif_vmem", "twostate", "exact_polar_brf", "rf_nospatial", "hybrid_50", "hybrid_25"]:
            for s in seeds_3:
                jobs.append(("psmnist", v, s))

        # dvs_d4: 3 seeds
        for v in ["lif_vmem", "twostate", "rf_nospatial", "exact_polar_brf", "hybrid_50", "hybrid_25"]:
            for s in seeds_3:
                jobs.append(("dvs_d4", v, s))

        # dvs_d12 & dvs_sew_d12: 4 core models x 3 seeds
        for v in ["lif_vmem", "rf_nospatial", "exact_polar_brf", "hybrid_50"]:
            for exp in ("dvs_d12", "dvs_sew_d12"):
                for s in seeds_3:
                    jobs.append((exp, v, s))

        # nmnist_shift: 3 core models x 3 seeds (2D+T Signed-DC + aB-IQ)
        for nt in ["lif", "rf_nospatial", "hybrid_50"]:
            for s in seeds_3:
                jobs.append(("nmnist_shift", f"{nt}__iq_alphabeta", s))

    if phase in ("phase2", "all"):
        # 6A: Readout ablation on cwru_cross (3 seeds)
        for ab in ["flatten", "iq_envelope", "no_signed_dc", "with_reset"]:
            for s in seeds_3:
                jobs.append(("cwru_cross", f"hybrid_50_prf__{ab}", s))
        # 6B: Explicit LIF vs w=0 RF on cwru_cross & dvs_d4 (3 seeds)
        for v in ["rf_w0_frozen", "rf_w0_learn"]:
            for exp in ("cwru_cross", "dvs_d4"):
                for s in seeds_3:
                    jobs.append((exp, v, s))
        # 6C: p_rf=0.75 Pareto completion (3 seeds; 0.0/0.25/0.50/1.0 already in Phase 1)
        for s in seeds_3:
            jobs.append(("cwru_cross", "hybrid_75_prf", s))
            jobs.append(("dvs_d4", "hybrid_75", s))
    return jobs


def run_single_job(exp: str, variant: str, seed: int, overwrite: bool = False, sanity: bool = False) -> str:
    os.makedirs("results/runs", exist_ok=True)
    os.makedirs("results/checkpoints", exist_ok=True)
    out_path = f"results/runs/{exp}__{variant}__s{seed}.json"
    ckpt_path = f"results/checkpoints/{exp}__{variant}__s{seed}.pt"

    if (not overwrite) and (not sanity) and os.path.exists(out_path):
        print(f"[SKIP] {out_path} already exists.", flush=True)
        return out_path

    set_seed(seed)
    t0 = time.time()
    ds_key = "dvs" if exp.startswith("dvs_") else ("nmnist" if exp == "nmnist_shift" else ("shd" if exp == "shd_d2" else exp))
    tr_ds, va_ds, te_ds, meta = _DATA(ds_key)

    model, cfg = build_model(exp, variant)
    model = model.to(DEVICE)
    epochs = 1 if sanity else cfg["epochs"]
    bs = cfg["batch_size"]
    is_2d = cfg["is_2d"]

    if DEVICE.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    def _to_tensors(ds):
        if isinstance(ds, tuple) and len(ds) == 2 and torch.is_tensor(ds[0]):
            return ds[0], ds[1]
        if hasattr(ds, "tensors"):
            return ds.tensors[0], ds.tensors[1]
        xs = torch.stack([ds[i][0] for i in range(len(ds))], dim=0)
        ys = torch.tensor([ds[i][1] for i in range(len(ds))], dtype=torch.long)
        return xs, ys

    x_tr, y_tr = _to_tensors(tr_ds)
    x_va, y_va = _to_tensors(va_ds)
    x_te, y_te = _to_tensors(te_ds)
    if sanity:
        x_tr, y_tr = x_tr[: min(len(x_tr), bs * 2)], y_tr[: min(len(y_tr), bs * 2)]
        x_va, y_va = x_va[: min(len(x_va), bs)], y_va[: min(len(y_va), bs)]
        x_te, y_te = x_te[: min(len(x_te), bs)], y_te[: min(len(y_te), bs)]

    x_tr_dev = x_tr.to(DEVICE, non_blocking=True)
    y_tr_dev = y_tr.to(DEVICE, non_blocking=True)
    x_va_dev = x_va.to(DEVICE, non_blocking=True)
    y_va_dev = y_va.to(DEVICE, non_blocking=True)
    x_te_dev = x_te.to(DEVICE, non_blocking=True)
    y_te_dev = y_te.to(DEVICE, non_blocking=True)
    eval_bs = max(bs, 512)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    crit = nn.CrossEntropyLoss()
    tap_layers = tuple(range(1, cfg["depth"] + 1))
    n_tr = len(x_tr_dev)
    tail_start = int(0.75 * epochs)

    best_va, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss, n_batches = 0.0, 0
        perm = torch.randperm(n_tr, device=DEVICE)
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs]
            xb = x_tr_dev[idx].float()
            yb = y_tr_dev[idx]
            x_seq = xb.permute(1, 0, 2, 3, 4).contiguous() if is_2d else xb.permute(1, 0, 2).contiguous()
            opt.zero_grad(set_to_none=True)
            if DEVICE.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if cfg["fr_reg"] > 0.0 and hasattr(model, "forward_with_intermediates"):
                        logits, taps = model.forward_with_intermediates(x_seq, tap_layers=tap_layers)
                        loss = crit(logits, yb) + cfg["fr_reg"] * rp.compute_branch_fr_loss(taps, model, target_fr=cfg["target_fr"])
                    else:
                        loss = crit(model(x_seq), yb)
            else:
                if cfg["fr_reg"] > 0.0 and hasattr(model, "forward_with_intermediates"):
                    logits, taps = model.forward_with_intermediates(x_seq, tap_layers=tap_layers)
                    loss = crit(logits, yb) + cfg["fr_reg"] * rp.compute_branch_fr_loss(taps, model, target_fr=cfg["target_fr"])
                else:
                    loss = crit(model(x_seq), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()
        if ep == 1 or ep == epochs or ep > tail_start or ep % 5 == 0:
            va_acc = evaluate(model, x_va_dev, y_va_dev, batch_size=eval_bs, is_2d=is_2d, shift=0)
            if va_acc > best_va:
                best_va = va_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  [EP] {exp}/{variant} s={seed} ep={ep:3d}/{epochs} "
                f"loss={ep_loss/max(n_batches,1):.4f} val={va_acc:.2f}% best={best_va:.2f}% ({time.time()-t0:.0f}s)",
                flush=True,
            )

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    if not sanity:
        torch.save(best_state, ckpt_path)

    shift_res = {f"shift_{k}": evaluate(model, x_te_dev, y_te_dev, batch_size=eval_bs, is_2d=is_2d, shift=k) for k in cfg["shifts"]}

    xb0 = x_te_dev[: min(32, len(x_te_dev))].float()
    x_sample = xb0.permute(1, 0, 2, 3, 4).contiguous() if is_2d else xb0.permute(1, 0, 2).contiguous()
    if isinstance(model, CWRU1DCNN):
        energy = measure_ann_cnn_energy(model, x_sample)
    else:
        meter = rp.EnergyMeter(model)
        energy = meter.measure(x_sample)
        meter.remove()

    # Quantization evaluation (BN-folded FP32, W16/S16, W8/S16, W8/S8)
    quant_res = {}
    if not isinstance(model, CWRU1DCNN):
        m_fold = rp.copy.deepcopy(model)
        m_fold.eval()
        rp.fold_all_batchnorms(m_fold)
        quant_res["fp32_folded"] = evaluate(m_fold.to(DEVICE), x_te_dev, y_te_dev, batch_size=eval_bs, is_2d=is_2d, shift=0)
        for tag, wb, sb, ib in [("w16_s16", 16, 16, 6), ("w8_s16", 8, 16, 6), ("w8_s8", 8, 8, 3)]:
            qm, qs = rp.quantize_model_fixed_point(model, weight_bits=wb, state_bits=sb, state_int_bits=ib, r_max=0.95)
            quant_res[tag] = {
                "acc": evaluate(qm.to(DEVICE), x_te_dev, y_te_dev, batch_size=eval_bs, is_2d=is_2d, shift=0),
                "bn_left": int(qs["remaining_bn_count"]),
                "max_pole": float(qs["max_quantized_pole_norm"]),
            }

    base_v = variant.split("__")[0]
    rec = {
        "exp": exp,
        "variant": variant,
        "seed": seed,
        "val_acc": best_va,
        "params": int(sum(p.numel() for p in model.parameters())),
        "state_sram_words": float(STATE_WORDS_ANALYTICAL.get(base_v, 0.0)),
        "time_s": float(time.time() - t0),
        "split_meta": meta,
        **shift_res,
        "energy": energy,
        "quant": quant_res,
    }
    if not sanity:
        with open(out_path, "w") as f:
            json.dump(rec, f, indent=2)
    print(
        f"[DONE] {exp}/{variant} s={seed}: S0={rec['shift_0']:.2f}% | "
        f"E_cs={energy['total_uj']:.2f} | E_w32={energy['total_with_weight_sram_uj']:.2f} | "
        f"E_w8={energy['total_with_weight_sram_8_uj']:.2f}uJ | {rec['time_s']:.1f}s",
        flush=True,
    )
    return out_path


def aggregate_results(phase: str = "all") -> None:
    import glob
    grouped: Dict[Tuple[str, str], List[Dict]] = {}
    for p in sorted(glob.glob("results/runs/*.json")):
        with open(p) as f:
            r = json.load(f)
        grouped.setdefault((r["exp"], r["variant"]), []).append(r)

    summary = {}
    for (exp, var), runs in sorted(grouped.items()):
        summary.setdefault(exp, {})
        def ms(vals):
            arr = np.asarray(vals, dtype=np.float64)
            return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}

        entry = {
            "n_seeds": len(runs),
            "params": runs[0]["params"],
            "state_sram_words": runs[0]["state_sram_words"],
        }
        for k in runs[0]:
            if k.startswith("shift_"):
                entry[k] = ms([r[k] for r in runs])
        for ek in ("total_uj", "total_with_weight_sram_uj", "total_with_weight_sram_8_uj", "param_sram_uj", "fr_dc", "fr_rf", "mean_fr"):
            entry[ek] = ms([r["energy"][ek] for r in runs])
        if runs[0]["quant"]:
            entry["quant"] = {
                "fp32_folded": ms([r["quant"]["fp32_folded"] for r in runs]),
                "w16_s16": ms([r["quant"]["w16_s16"]["acc"] for r in runs]),
                "w8_s16": ms([r["quant"]["w8_s16"]["acc"] for r in runs]),
                "w8_s8": ms([r["quant"]["w8_s8"]["acc"] for r in runs]),
            }
        summary[exp][var] = entry

    os.makedirs("results", exist_ok=True)
    with open(f"results/summary_{phase}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved results/summary_{phase}.json ({len(grouped)} groups).", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=str, default="")
    ap.add_argument("--variant", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--phase", type=str, default="phase1", choices=["shd_check", "seed42", "seed42_fix", "seed42_all", "phase1", "phase2", "all"])
    ap.add_argument("--list-jobs", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--sanity", action="store_true")
    args = ap.parse_args()

    if args.list_jobs:
        jobs = get_phase_jobs(args.phase)
        print(f"Total jobs for {args.phase}: {len(jobs)}")
        for j in jobs[:15]:
            print(" ", j)
    elif args.aggregate:
        aggregate_results(args.phase)
    elif args.exp and args.variant:
        run_single_job(args.exp, args.variant, args.seed, overwrite=args.overwrite, sanity=args.sanity)
    else:
        for exp, var, s in get_phase_jobs(args.phase):
            run_single_job(exp, var, s, overwrite=args.overwrite, sanity=args.sanity)
        aggregate_results(args.phase)
