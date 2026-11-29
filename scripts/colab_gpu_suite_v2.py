"""
Hardened GPU Benchmark & Mechanistic Suite v2 for RF-Preserve.

All 13 tasks support:
  - `--sanity` (1 epoch, <=3 batches, 1 seed — fast CPU/GPU dry-run)
  - `--offline-sanity` (uses synthetic tensors for large Tonic/Torchvision datasets during offline CPU gate)
  - Incremental JSON saves (`results/v2_<task>.json`) and resume-on-crash

Usage:
  python -u scripts/colab_gpu_suite_v2.py --sanity --offline-sanity --tasks ALL
  python -u scripts/colab_gpu_suite_v2.py --tasks lif_abs_vmem_shd lambda_sweep omega_zero_ablation
"""

import argparse
import copy
import json
import math
import os
import resource
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import DeepSpikingResNet, SpikingSHDNet
from src.energy import EnergyMeter
from src.spectral import compute_temporal_power_spectrum, compute_spatial_power_spectrum, compute_band_energies
from src.data import (
    load_shd_data,
    load_dvs_gesture_data,
    load_mnist_full_t4,
    load_cifar10_t4,
    load_psmnist_data,
    load_nmnist_full,
    load_cwru_data,
    make_motion_freq_dataset,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    torch.cuda.reset_peak_memory_stats()

_AMP_STATS = {"steps": 0, "skips": 0}
_SEED_OVERRIDE = None
_SHARD_TAG = ""
_SKIP_NOREC = False
_CWRU_VARIANT = ""

ALL_TASKS = [
    "lif_abs_vmem_shd",
    "shd_v2",
    "dvs_gesture",
    "mnist_full_t4",
    "cifar10_t4",
    "lambda_sweep",
    "omega_zero_ablation",
    "detached_reset",
    "brf_tuning",
    "flicker_5seed",
    "hybrid50_psmnist",
    "hybrid50_retention",
    "nmnist_fix",
    "motion_freq_v2_energy",
    "shd_v2_terminal_check",
    "cwru",
]


def _json_path(name: str) -> str:
    suffix = f"_{_SHARD_TAG}" if _SHARD_TAG else ""
    return os.path.join("results", f"v2_{name}{suffix}.json")


def load_json(name: str) -> dict:
    path = _json_path(name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path) as f:
            return json.load(f)
    return {}


def save_json(name: str, data: dict):
    os.makedirs("results", exist_ok=True)
    path = _json_path(name)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)
    if os.environ.get("RF_MODAL_COMMIT") == "1":
        try:
            import modal
            modal.Volume.from_name("rf-preserve-vol").commit()
        except Exception as e:
            print(f"[WARN] volume.commit() failed: {e}", flush=True)
    print(f"[SAVED] {path}", flush=True)


def _causal_shift(x: torch.Tensor, shift: int, dim: int = 1) -> torch.Tensor:
    """Causal zero-padded temporal shift (no circular wrap-around)."""
    if shift <= 0:
        return x
    pad = torch.zeros(*x.shape[:dim], shift, *x.shape[dim + 1 :], dtype=x.dtype, device=x.device)
    shifted = torch.cat([pad, x], dim=dim)
    return shifted.narrow(dim, 0, x.shape[dim])


def eval_2d(model: nn.Module, loader: DataLoader, timesteps: int, expand_static: bool = False, max_batches: int = 0) -> float:
    model.eval()
    c, tot = 0, 0
    with torch.no_grad():
        for b_idx, (xb, yb) in enumerate(loader):
            if max_batches and b_idx >= max_batches:
                break
            xb = xb.to(DEVICE, non_blocking=True).float()
            yb = yb.to(DEVICE, non_blocking=True)
            x_seq = xb.unsqueeze(0).expand(timesteps, -1, -1, -1, -1) if expand_static else xb.permute(1, 0, 2, 3, 4)
            c += int((model(x_seq).argmax(1) == yb).sum().item())
            tot += yb.size(0)
    return 100.0 * c / max(tot, 1)


def train_2d(
    model: nn.Module,
    tr_l: DataLoader,
    val_l: DataLoader,
    timesteps: int,
    epochs: int,
    lr: float = 3e-3,
    expand_static: bool = False,
    sanity: bool = False,
) -> Tuple[nn.Module, float]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    use_amp = DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_val, best_state = -1.0, None
    max_b = 3 if sanity else 0
    for _ in range(epochs):
        model.train()
        for b_idx, (xb, yb) in enumerate(tr_l):
            if max_b and b_idx >= max_b:
                break
            xb = xb.to(DEVICE, non_blocking=True).float()
            yb = yb.to(DEVICE, non_blocking=True)
            x_seq = xb.unsqueeze(0).expand(timesteps, -1, -1, -1, -1) if expand_static else xb.permute(1, 0, 2, 3, 4)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = F.cross_entropy(model(x_seq), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            prev_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if use_amp:
                _AMP_STATS["steps"] += 1
                if scaler.get_scale() < prev_scale:
                    _AMP_STATS["skips"] += 1
        sched.step()
        va = eval_2d(model, val_l, timesteps=timesteps, expand_static=expand_static, max_batches=max_b)
        if va >= best_val:
            best_val, best_state = va, copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val


def measure_energy(model: nn.Module, x_sample: torch.Tensor) -> dict:
    model.eval()
    meter = EnergyMeter(model)
    em = meter.measure(x_sample.to(DEVICE).float())
    meter.remove()
    return em


def register_omega_band_knockout(model: nn.Module, lo: float, hi: float):
    hooks = []
    n_knocked, n_total = 0, 0
    for m in model.modules():
        if hasattr(m, "raw_omega"):
            with torch.no_grad():
                omega = math.pi * torch.sigmoid(m.raw_omega.detach()).view(-1)
                mask = ((omega >= lo) & (omega < hi)).to(DEVICE)
                n_knocked += int(mask.sum().item())
                n_total += int(mask.numel())

            def make_hook(msk):
                def hk(mod, inp, out):
                    if msk.any():
                        out = out.clone()
                        out[:, :, msk] = 0.0
                    return out
                return hk

            hooks.append(m.register_forward_hook(make_hook(mask)))
    return hooks, n_knocked, n_total


def _run_shd_suite(
    task_name: str,
    configs: List[Tuple[str, str, str]],
    hidden_dim: int,
    depth: int,
    dropout: float,
    epochs: int,
    seeds: Tuple[int, ...],
    speaker_disjoint: bool,
    sanity: bool,
    offline_sanity: bool,
    augment: bool = False,
    recurrent: bool = False,
):
    print(f"\n=== [{task_name}] SHD Suite (hidden={hidden_dim}, depth={depth}, ep={epochs}, sanity={sanity}) ===", flush=True)
    if offline_sanity and sanity:
        g = torch.Generator().manual_seed(42)
        x_tr, y_tr = (torch.rand(64, 100, 140, generator=g) > 0.9).float(), torch.arange(64) % 20
        x_val, y_val = (torch.rand(32, 100, 140, generator=g) > 0.9).float(), torch.arange(32) % 20
        x_te, y_te = (torch.rand(32, 100, 140, generator=g) > 0.9).float(), torch.arange(32) % 20
        meta = {"split_mode": "offline_sanity"}
    else:
        (x_tr, y_tr), (x_val, y_val), (x_te, y_te), meta = load_shd_data(speaker_disjoint=speaker_disjoint)
    print(f"  Split meta: {meta}", flush=True)

    tr_l = DataLoader(TensorDataset(x_tr, y_tr), batch_size=256, shuffle=True)
    val_l = DataLoader(TensorDataset(x_val, y_val), batch_size=256, shuffle=False)
    te_l = DataLoader(TensorDataset(x_te, y_te), batch_size=256, shuffle=False)

    if sanity:
        configs = configs[:2]
        seeds = (42,)
        epochs = 1
    elif _SEED_OVERRIDE is not None:
        seeds = _SEED_OVERRIDE
    max_b = 3 if sanity else 0

    out = {} if sanity else load_json(task_name)
    out.setdefault("_meta", meta)
    os.makedirs("results/checkpoints", exist_ok=True)
    for cfg in configs:
        if len(cfg) == 5:
            name, nt, rm, s_dc, t_nr = cfg
        else:
            name, nt, rm = cfg
            s_dc, t_nr = False, False
        existing_runs = [] if sanity else list(out.get(name, {}).get("runs", []))
        done_seeds = {r["seed"] for r in existing_runs}
        if not sanity and len(done_seeds) >= len(seeds):
            print(f"  [SKIP] {name}", flush=True)
            continue
        runs = existing_runs
        for s in seeds:
            if s in done_seeds:
                continue
            torch.manual_seed(s)
            np.random.seed(s)
            model = SpikingSHDNet(
                in_channels=140,
                hidden_dim=hidden_dim,
                num_classes=20,
                depth=depth,
                num_chunks=5,
                neuron_type=nt,
                dropout=dropout,
                readout_mode=rm,
                recurrent=recurrent,
                signed_dc=s_dc,
                terminal_no_reset=t_nr,
            ).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
            best_val, best_state = -1.0, None
            t0 = time.time()
            for _ in range(epochs):
                model.train()
                for b_idx, (xb, yb) in enumerate(tr_l):
                    if max_b and b_idx >= max_b:
                        break
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    if augment:
                        # EventDrop (10%) + light SpecAugment frequency-channel masking (10%)
                        xb = xb * (torch.rand_like(xb) > 0.10).float()
                        ch_mask = (torch.rand(xb.shape[0], 1, xb.shape[2], device=xb.device) > 0.10).float()
                        xb = xb * ch_mask
                    opt.zero_grad()
                    loss = F.cross_entropy(model(xb.permute(1, 0, 2)), yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                model.eval()
                with torch.no_grad():
                    c, tot = 0, 0
                    for b_idx, (xb, yb) in enumerate(val_l):
                        if max_b and b_idx >= max_b:
                            break
                        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                        c += int((model(xb.permute(1, 0, 2)).argmax(1) == yb).sum().item())
                        tot += yb.size(0)
                    va = 100.0 * c / max(tot, 1)
                if va >= best_val:
                    best_val, best_state = va, copy.deepcopy(model.state_dict())
            model.load_state_dict(best_state)
            if not sanity:
                torch.save(best_state, f"results/checkpoints/{task_name}_{name}_s{s}.pt")
            model.eval()
            shifts = {}
            with torch.no_grad():
                tr_c, tr_tot = 0, 0
                for b_idx, (xb, yb) in enumerate(tr_l):
                    if max_b and b_idx >= max_b:
                        break
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    tr_c += int((model(xb.permute(1, 0, 2)).argmax(1) == yb).sum().item())
                    tr_tot += yb.size(0)
                train_acc = 100.0 * tr_c / max(tr_tot, 1)
                for dt in (0, 2, 4, 8):
                    c, tot = 0, 0
                    for b_idx, (xb, yb) in enumerate(te_l):
                        if max_b and b_idx >= max_b:
                            break
                        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                        if dt > 0:
                            xb = _causal_shift(xb, dt, dim=1)
                        c += int((model(xb.permute(1, 0, 2)).argmax(1) == yb).sum().item())
                        tot += yb.size(0)
                    shifts[f"shift_{dt}"] = 100.0 * c / max(tot, 1)
            runs.append({
                "seed": s,
                "train_acc": train_acc,
                "val_acc": best_val,
                "ro_params": sum(p.numel() for p in model.classifier.parameters()),
                "time_s": time.time() - t0,
                **shifts,
            })
            print(f"  {name:<16} s={s}: tr={train_acc:.2f}% val={best_val:.2f}% s0={shifts['shift_0']:.2f}% s8={shifts['shift_8']:.2f}% ({time.time()-t0:.1f}s)", flush=True)
            out[name] = {
                "ro_params": runs[0]["ro_params"],
                "shift_0_mean": float(np.mean([r["shift_0"] for r in runs])),
                "shift_0_std": float(np.std([r["shift_0"] for r in runs])),
                "shift_8_mean": float(np.mean([r["shift_8"] for r in runs])),
                "runs": runs,
            }
            if not sanity:
                save_json(task_name, out)


def run_lif_abs_vmem_shd(sanity: bool = False, offline_sanity: bool = False):
    configs = [
        ("lif_abs_vmem", "lif", "vmem_abs_mean"),
        ("lif_vmem", "lif", "vmem_mean"),
        ("hybrid_50_iq", "hybrid_50", "iq_envelope"),
    ]
    _run_shd_suite("lif_abs_vmem_shd", configs, hidden_dim=128, depth=3, dropout=0.1, epochs=20, seeds=(42, 43, 44), speaker_disjoint=False, sanity=sanity, offline_sanity=offline_sanity)


def run_shd_v2(sanity: bool = False, offline_sanity: bool = False):
    configs = [
        ("lif_mean", "lif", "mean"),
        ("lif_vmem", "lif", "vmem_mean"),
        ("lif_abs_vmem", "lif", "vmem_abs_mean"),
        ("rf_1d_mean", "rf_1d", "mean"),
        ("rf_1d_flatten", "rf_1d", "flatten"),
        ("rf_1d_iq", "rf_1d", "iq_envelope"),
        ("rf_1d_iq_ab", "rf_1d", "iq_alphabeta"),
        ("hybrid_50_iq", "hybrid_50", "iq_envelope"),
        ("hybrid_50_iq_ab", "hybrid_50", "iq_alphabeta"),
        ("brf_mean", "brf", "mean"),
        ("twostate_mean", "twostate", "mean"),
        ("prf_iq", "prf", "iq_envelope"),
    ]
    _run_shd_suite("shd_v2", configs, hidden_dim=256, depth=2, dropout=0.25, epochs=100, seeds=(42, 43, 44), speaker_disjoint=True, sanity=sanity, offline_sanity=offline_sanity, augment=True, recurrent=True)
    if not _SKIP_NOREC:
        norec_configs = [
            ("lif_abs_vmem", "lif", "vmem_abs_mean"),
            ("rf_1d_flatten", "rf_1d", "flatten"),
            ("hybrid_50_iq", "hybrid_50", "iq_envelope"),
            ("hybrid_50_iq_ab", "hybrid_50", "iq_alphabeta"),
        ]
        _run_shd_suite("shd_v2_norec", norec_configs, hidden_dim=256, depth=2, dropout=0.25, epochs=100, seeds=(42, 43, 44), speaker_disjoint=True, sanity=sanity, offline_sanity=offline_sanity, augment=True, recurrent=False)


def run_shd_v2_terminal_check(sanity: bool = False, offline_sanity: bool = False):
    configs = [
        ("hybrid_50_signed_noreset_iq_ab", "hybrid_50", "iq_alphabeta", True, True),
        ("hybrid_50_signed_noreset_iq", "hybrid_50", "iq_envelope", True, True),
        ("hybrid_50_signed_prf_iq_ab", "hybrid_50_prf", "iq_alphabeta", True, True),
        ("prf_iq_ab", "prf", "iq_alphabeta", False, False),
    ]
    tc_seeds = (42,) if _SEED_OVERRIDE is None else _SEED_OVERRIDE
    _run_shd_suite("shd_v2_terminal_check", configs, hidden_dim=256, depth=2, dropout=0.25, epochs=100, seeds=tc_seeds, speaker_disjoint=True, sanity=sanity, offline_sanity=offline_sanity, augment=True, recurrent=True)


def run_cwru_suite(sanity: bool = False, offline_sanity: bool = False):
    print(f"\n=== [cwru] CWRU 12kHz Bearing Fault Suite (hidden=128, depth=3, ep=30, sanity={sanity}) ===", flush=True)
    if offline_sanity and sanity:
        g = torch.Generator().manual_seed(42)
        tr_ds = TensorDataset(torch.randn(64, 128, 1, generator=g), torch.arange(64) % 10)
        val_ds = TensorDataset(torch.randn(32, 128, 1, generator=g), torch.arange(32) % 10)
        te_ds = TensorDataset(torch.randn(32, 128, 1, generator=g), torch.arange(32) % 10)
        meta = {"split_mode": "offline_sanity"}
    else:
        tr_ds, val_ds, te_ds, meta = load_cwru_data(timesteps=128)
    print(f"  Split meta: {meta}", flush=True)

    tr_x, tr_y = tr_ds.tensors[0].to(DEVICE), tr_ds.tensors[1].to(DEVICE)
    va_x, va_y = val_ds.tensors[0].to(DEVICE), val_ds.tensors[1].to(DEVICE)
    te_x, te_y = te_ds.tensors[0].to(DEVICE), te_ds.tensors[1].to(DEVICE)
    bs = 512

    configs = [
        ("lif_mean", "lif", "mean", False, False),
        ("lif_vmem", "lif", "vmem_mean", False, False),
        ("lif_abs_vmem", "lif", "vmem_abs_mean", False, False),
        ("twostate_mean", "twostate", "mean", False, False),
        ("brf_mean", "brf", "mean", False, False),
        ("rf_1d_flatten", "rf_1d", "flatten", False, False),
        ("prf_iq", "prf", "iq_envelope", False, True),
        ("prf_iq_ab", "prf", "iq_alphabeta", False, True),
        ("hybrid_50_signed_noreset_iq_ab", "hybrid_50", "iq_alphabeta", True, True),
        ("hybrid_50_signed_prf_iq_ab", "hybrid_50_prf", "iq_alphabeta", True, True),
    ]
    if _CWRU_VARIANT:
        configs = [c for c in configs if c[0] == _CWRU_VARIANT]
        if not configs:
            raise ValueError(f"Unknown CWRU variant: {_CWRU_VARIANT}")
    seeds = (42,) if sanity else ((42, 43, 44) if _SEED_OVERRIDE is None else _SEED_OVERRIDE)
    epochs = 1 if sanity else 30
    if sanity:
        configs = configs[:2]
    max_b = 3 if sanity else 0

    out = {} if sanity else load_json("cwru")
    out.setdefault("_meta", meta)
    os.makedirs("results/checkpoints", exist_ok=True)
    sample_x = te_x[:1].permute(1, 0, 2)

    def _eval_tensor(mod, x_t, y_t):
        c, tot = 0, len(y_t)
        for b_idx, start in enumerate(range(0, tot, bs)):
            if max_b and b_idx >= max_b:
                tot = start
                break
            xb = x_t[start : start + bs]
            yb = y_t[start : start + bs]
            c += int((mod(xb.permute(1, 0, 2)).argmax(1) == yb).sum().item())
        return 100.0 * c / max(tot, 1)

    for name, nt, rm, s_dc, t_nr in configs:
        existing_runs = [] if sanity else list(out.get(name, {}).get("runs", []))
        done_seeds = {r["seed"] for r in existing_runs}
        if not sanity and len(done_seeds) >= len(seeds):
            print(f"  [SKIP] {name}", flush=True)
            continue
        runs = existing_runs
        for s in seeds:
            if s in done_seeds:
                continue
            torch.manual_seed(s)
            np.random.seed(s)
            model = SpikingSHDNet(
                in_channels=1,
                hidden_dim=128,
                num_classes=10,
                depth=3,
                num_chunks=8,
                neuron_type=nt,
                dropout=0.1,
                readout_mode=rm,
                recurrent=False,
                signed_dc=s_dc,
                terminal_no_reset=t_nr,
            ).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
            best_val, best_state = -1.0, None
            t0 = time.time()
            for _ in range(epochs):
                model.train()
                perm = torch.randperm(len(tr_x), device=DEVICE)
                for b_idx, start in enumerate(range(0, len(tr_x), bs)):
                    if max_b and b_idx >= max_b:
                        break
                    idx = perm[start : start + bs]
                    xb, yb = tr_x[idx], tr_y[idx]
                    opt.zero_grad()
                    loss = F.cross_entropy(model(xb.permute(1, 0, 2)), yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                model.eval()
                with torch.no_grad():
                    va = _eval_tensor(model, va_x, va_y)
                if va >= best_val:
                    best_val, best_state = va, copy.deepcopy(model.state_dict())
            model.load_state_dict(best_state)
            if not sanity:
                torch.save(best_state, f"results/checkpoints/cwru_{name}_s{s}.pt")
            model.eval()
            shifts = {}
            with torch.no_grad():
                for dt in (0, 8, 16):
                    x_eval = _causal_shift(te_x, dt, dim=1) if dt > 0 else te_x
                    shifts[f"shift_{dt}"] = _eval_tensor(model, x_eval, te_y)
            meter = EnergyMeter(model)
            energy = meter.measure(sample_x)
            meter.remove()
            runs.append({
                "seed": s,
                "val_acc": best_val,
                "ro_params": sum(p.numel() for p in model.classifier.parameters()),
                "time_s": time.time() - t0,
                "energy": energy,
                **shifts,
            })
            print(
                f"  {name:<30} s={s}: val={best_val:.2f}% s0={shifts['shift_0']:.2f}% "
                f"s8={shifts['shift_8']:.2f}% s16={shifts['shift_16']:.2f}% "
                f"E={energy['total_uj']:.2f}uJ Ew={energy['total_with_weight_sram_uj']:.2f}uJ ({time.time()-t0:.1f}s)",
                flush=True,
            )
            out[name] = {
                "ro_params": runs[0]["ro_params"],
                "shift_0_mean": float(np.mean([r["shift_0"] for r in runs])),
                "shift_0_std": float(np.std([r["shift_0"] for r in runs])),
                "shift_8_mean": float(np.mean([r["shift_8"] for r in runs])),
                "shift_8_std": float(np.std([r["shift_8"] for r in runs])),
                "shift_16_mean": float(np.mean([r["shift_16"] for r in runs])),
                "shift_16_std": float(np.std([r["shift_16"] for r in runs])),
                "total_uj_mean": float(np.mean([r["energy"]["total_uj"] for r in runs])),
                "total_with_weight_sram_uj_mean": float(np.mean([r["energy"]["total_with_weight_sram_uj"] for r in runs])),
                "runs": runs,
            }
            if not sanity:
                save_json("cwru", out)

    if not sanity and "hybrid_50_signed_prf_iq_ab" in out:
        from scipy.stats import ttest_ind
        hyb_s0 = [r["shift_0"] for r in out["hybrid_50_signed_prf_iq_ab"]["runs"]]
        hyb_s16 = [r["shift_16"] for r in out["hybrid_50_signed_prf_iq_ab"]["runs"]]
        pvals = {}
        for base in ("lif_mean", "lif_vmem", "lif_abs_vmem", "twostate_mean", "brf_mean", "rf_1d_flatten", "prf_iq", "prf_iq_ab"):
            if base in out and len(out[base]["runs"]) >= 2 and len(hyb_s0) >= 2:
                b_s0 = [r["shift_0"] for r in out[base]["runs"]]
                b_s16 = [r["shift_16"] for r in out[base]["runs"]]
                pvals[f"vs_{base}_s0"] = float(ttest_ind(hyb_s0, b_s0, equal_var=False).pvalue)
                pvals[f"vs_{base}_s16"] = float(ttest_ind(hyb_s16, b_s16, equal_var=False).pvalue)
        out["_welch_pvalues"] = pvals
        save_json("cwru", out)
        print("  Welch p-values:", pvals, flush=True)


def run_dvs_gesture(sanity: bool = False, offline_sanity: bool = False):
    print(f"\n=== [dvs_gesture] DVS128-Gesture Depth Scaling (sanity={sanity}) ===", flush=True)
    (x_tr, y_tr), (x_val, y_val), (x_te, y_te), meta = load_dvs_gesture_data(
        timesteps=16, size=64, synthetic_for_test=(sanity and offline_sanity)
    )
    print(f"  Split meta: {meta}", flush=True)
    tr_l = DataLoader(TensorDataset(x_tr, y_tr), batch_size=16, shuffle=True)
    val_l = DataLoader(TensorDataset(x_val, y_val), batch_size=16, shuffle=False)
    te_l = DataLoader(TensorDataset(x_te, y_te), batch_size=16, shuffle=False)
    x_en = x_te[:16].permute(1, 0, 2, 3, 4)

    depths = [4] if sanity else [4, 8, 12]
    variants = ["lif", "hybrid_50"] if sanity else ["lif", "brf", "hybrid_stage", "hybrid_50", "rf_nospatial"]
    seeds = (42,) if sanity else (_SEED_OVERRIDE if _SEED_OVERRIDE is not None else (42, 43, 44))
    epochs = 1 if sanity else 50

    out = {} if sanity else load_json("dvs_gesture")
    pos_vals = x_te[x_te > 0]
    active_mean = float(pos_vals.mean().item()) if pos_vals.numel() > 0 else 1.0
    active_std = max(float(pos_vals.std().item()) if pos_vals.numel() > 1 else 1.0, 1e-6)
    meta = {**meta, "active_mean": active_mean, "active_std": active_std}
    out.setdefault("_meta", meta)
    os.makedirs("results/checkpoints", exist_ok=True)
    for nt in variants:
        out.setdefault(nt, {})
        for d in depths:
            dk = str(d)
            existing_runs = [] if sanity else list(out[nt].get(dk, {}).get("runs", []))
            done_seeds = {r["seed"] for r in existing_runs}
            if not sanity and len(done_seeds) >= len(seeds):
                print(f"  [SKIP] {nt} D={d}", flush=True)
                continue
            runs = existing_runs
            for s in seeds:
                if s in done_seeds:
                    continue
                torch.manual_seed(s)
                np.random.seed(s)
                t0 = time.time()
                model = DeepSpikingResNet(
                    in_channels=2, channels=32, num_classes=11, depth=d, timesteps=16,
                    neuron_type=nt, pool_size=2, downsample=True,
                ).to(DEVICE)
                # Safe DVS augmentation: random zero-pad spatial shift (+/-4 px) + 10% EventDrop (NO HFlip!)
                opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
                bv, bs = -1.0, None
                max_b = 3 if sanity else 0
                for _ in range(epochs):
                    model.train()
                    for b_idx, (xb, yb) in enumerate(tr_l):
                        if max_b and b_idx >= max_b:
                            break
                        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                        dx = int(torch.randint(-4, 5, (1,)).item())
                        dy = int(torch.randint(-4, 5, (1,)).item())
                        if dx != 0 or dy != 0:
                            pad = F.pad(xb, (4, 4, 4, 4))
                            xb = pad[:, :, :, 4 + dy : 4 + dy + 64, 4 + dx : 4 + dx + 64]
                        xb = xb * (torch.rand_like(xb) > 0.10).float()
                        opt.zero_grad()
                        loss = F.cross_entropy(model(xb.permute(1, 0, 2, 3, 4)), yb)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    sched.step()
                    va = eval_2d(model, val_l, timesteps=16, max_batches=max_b)
                    if va >= bv:
                        bv, bs = va, copy.deepcopy(model.state_dict())
                if bs is not None:
                    model.load_state_dict(bs)
                    if not sanity:
                        torch.save(bs, f"results/checkpoints/dvs_{nt}_D{d}_s{s}.pt")
                tr_acc = eval_2d(model, tr_l, timesteps=16, max_batches=3 if sanity else 0)
                ta = eval_2d(model, te_l, timesteps=16, max_batches=3 if sanity else 0)
                em = measure_energy(model, x_en)
                with torch.no_grad():
                    _, taps = model.forward_with_intermediates(x_en.to(DEVICE), tap_layers=tuple(range(1, d + 1)))
                layer_frs = [float(taps[i].mean().item()) for i in range(1, d + 1)]
                extra = {}
                if d in (8, 12):
                    t_idx = torch.arange(16, dtype=torch.float32).view(1, 16, 1, 1, 1)
                    for amp in (0.1, 0.25, 0.5):
                        te_raw = DataLoader(TensorDataset(torch.clamp(x_te + amp * torch.sin(1.25 * t_idx), min=0.0), y_te), batch_size=16)
                        extra[f"flicker_raw_{amp}"] = eval_2d(model, te_raw, timesteps=16, max_batches=3 if sanity else 0)
                        te_rel = DataLoader(TensorDataset(torch.clamp(x_te + amp * active_std * torch.sin(1.25 * t_idx), min=0.0), y_te), batch_size=16)
                        extra[f"flicker_rel_{amp}"] = eval_2d(model, te_rel, timesteps=16, max_batches=3 if sanity else 0)
                    for dt_s in (1, 2, 4, 8):
                        te_shf = DataLoader(TensorDataset(_causal_shift(x_te, dt_s, dim=1), y_te), batch_size=16)
                        extra[f"shift_{dt_s}"] = eval_2d(model, te_shf, timesteps=16, max_batches=3 if sanity else 0)
                runs.append({"seed": s, "train_acc": tr_acc, "val_acc": bv, "test_acc": ta, "layer_frs": layer_frs, "time_s": time.time() - t0, **em, **extra})
                print(f"  DVS {nt:<12} D={d} s={s}: tr={tr_acc:.2f}% val={bv:.2f}% test={ta:.2f}% tot={em['total_uj']:.2f}uJ ({time.time()-t0:.1f}s)", flush=True)
                out[nt][dk] = {
                    "test_acc_mean": float(np.mean([r["test_acc"] for r in runs])),
                    "test_acc_std": float(np.std([r["test_acc"] for r in runs])),
                    "total_uj_mean": float(np.mean([r["total_uj"] for r in runs])),
                    "eer_total_mean": float(np.mean([r["eer_total"] for r in runs])),
                    "layer_frs_mean": np.mean([r["layer_frs"] for r in runs], axis=0).tolist(),
                    "runs": runs,
                }
                if not sanity:
                    save_json("dvs_gesture", out)


def run_mnist_full_t4(sanity: bool = False, offline_sanity: bool = False):
    print(f"\n=== [mnist_full_t4] Full MNIST 50k/10k/10k T=4 (sanity={sanity}) ===", flush=True)
    if sanity and offline_sanity:
        g = torch.Generator().manual_seed(42)
        tr_ds = TensorDataset(torch.randn(64, 1, 28, 28, generator=g), torch.arange(64) % 10)
        val_ds = TensorDataset(torch.randn(32, 1, 28, 28, generator=g), torch.arange(32) % 10)
        te_ds = TensorDataset(torch.randn(32, 1, 28, 28, generator=g), torch.arange(32) % 10)
    else:
        tr_ds, val_ds, te_ds = load_mnist_full_t4()
    tr_l = DataLoader(tr_ds, batch_size=256, shuffle=True, pin_memory=(DEVICE.type == "cuda"))
    val_l = DataLoader(val_ds, batch_size=256, shuffle=False, pin_memory=(DEVICE.type == "cuda"))
    te_l = DataLoader(te_ds, batch_size=256, shuffle=False, pin_memory=(DEVICE.type == "cuda"))
    x_en = next(iter(te_l))[0][:32].unsqueeze(0).expand(4, -1, -1, -1, -1)

    variants = [("0%", "lif"), ("50%", "hybrid_50")] if sanity else [("0%", "lif"), ("25%", "hybrid_25"), ("50%", "hybrid_50"), ("75%", "hybrid_75"), ("Stage", "hybrid_stage"), ("100%", "rf_nospatial")]
    seeds = (42,) if sanity else (_SEED_OVERRIDE if _SEED_OVERRIDE is not None else (42, 43, 44))
    epochs = 1 if sanity else 10
    out = {} if sanity else load_json("mnist_full_t4")

    for lbl, nt in variants:
        existing_runs = [] if sanity else list(out.get(lbl, {}).get("runs", []))
        done_seeds = {r["seed"] for r in existing_runs}
        if not sanity and len(done_seeds) >= len(seeds):
            print(f"  [SKIP] {lbl}", flush=True)
            continue
        runs = existing_runs
        for s in seeds:
            if s in done_seeds:
                continue
            torch.manual_seed(s)
            np.random.seed(s)
            t0 = time.time()
            mod = DeepSpikingResNet(in_channels=1, channels=16, num_classes=10, depth=8, timesteps=4, neuron_type=nt, pool_size=2).to(DEVICE)
            mod, bv = train_2d(mod, tr_l, val_l, timesteps=4, epochs=epochs, expand_static=True, sanity=sanity)
            ta = eval_2d(mod, te_l, timesteps=4, expand_static=True, max_batches=3 if sanity else 0)
            em = measure_energy(mod, x_en)
            runs.append({"seed": s, "val_acc": bv, "test_acc": ta, "time_s": time.time() - t0, **em})
            print(f"  MNIST-Full T=4 {lbl:<5} s={s}: test={ta:.2f}% tot={em['total_uj']:.2f}uJ ({time.time()-t0:.1f}s)", flush=True)
            out[lbl] = {"neuron_type": nt, "test_acc_mean": float(np.mean([r["test_acc"] for r in runs])), "test_acc_std": float(np.std([r["test_acc"] for r in runs])), "total_uj_mean": float(np.mean([r["total_uj"] for r in runs])), "runs": runs}
            if not sanity:
                save_json("mnist_full_t4", out)


def run_cifar10_t4(sanity: bool = False, offline_sanity: bool = False):
    print(f"\n=== [cifar10_t4] CIFAR-10 45k/5k/10k T=4 (sanity={sanity}) ===", flush=True)
    if sanity and offline_sanity:
        g = torch.Generator().manual_seed(42)
        tr_ds = TensorDataset(torch.randn(64, 3, 32, 32, generator=g), torch.arange(64) % 10)
        val_ds = TensorDataset(torch.randn(32, 3, 32, 32, generator=g), torch.arange(32) % 10)
        te_ds = TensorDataset(torch.randn(32, 3, 32, 32, generator=g), torch.arange(32) % 10)
    else:
        tr_ds, val_ds, te_ds = load_cifar10_t4()
    tr_l = DataLoader(tr_ds, batch_size=256, shuffle=True, num_workers=0 if offline_sanity else 2, pin_memory=(DEVICE.type == "cuda"))
    val_l = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0 if offline_sanity else 2, pin_memory=(DEVICE.type == "cuda"))
    te_l = DataLoader(te_ds, batch_size=256, shuffle=False, num_workers=0 if offline_sanity else 2, pin_memory=(DEVICE.type == "cuda"))
    x_en = next(iter(te_l))[0][:32].unsqueeze(0).expand(4, -1, -1, -1, -1)

    variants = ["lif", "hybrid_50"] if sanity else ["lif", "hybrid_25", "hybrid_stage", "hybrid_50", "rf_nospatial"]
    seeds = (42,) if sanity else (_SEED_OVERRIDE if _SEED_OVERRIDE is not None else (42, 43, 44))
    epochs = 1 if sanity else 50
    out = {} if sanity else load_json("cifar10_t4")

    for nt in variants:
        existing_runs = [] if sanity else list(out.get(nt, {}).get("runs", []))
        done_seeds = {r["seed"] for r in existing_runs}
        if not sanity and len(done_seeds) >= len(seeds):
            print(f"  [SKIP] {nt}", flush=True)
            continue
        runs = existing_runs
        for s in seeds:
            if s in done_seeds:
                continue
            torch.manual_seed(s)
            np.random.seed(s)
            t0 = time.time()
            mod = DeepSpikingResNet(in_channels=3, channels=48, num_classes=10, depth=8, timesteps=4, neuron_type=nt, pool_size=2, downsample=True).to(DEVICE)
            mod, bv = train_2d(mod, tr_l, val_l, timesteps=4, epochs=epochs, expand_static=True, sanity=sanity)
            ta = eval_2d(mod, te_l, timesteps=4, expand_static=True, max_batches=3 if sanity else 0)
            em = measure_energy(mod, x_en)
            runs.append({"seed": s, "val_acc": bv, "test_acc": ta, "time_s": time.time() - t0, **em})
            print(f"  CIFAR10 T=4 {nt:<12} s={s}: test={ta:.2f}% tot={em['total_uj']:.2f}uJ ({time.time()-t0:.1f}s)", flush=True)
            out[nt] = {
                "test_acc_mean": float(np.mean([r["test_acc"] for r in runs])),
                "test_acc_std": float(np.std([r["test_acc"] for r in runs])),
                "total_uj_mean": float(np.mean([r["total_uj"] for r in runs])),
                "runs": runs,
            }
            if not sanity:
                save_json("cifar10_t4", out)


def run_lambda_sweep(sanity: bool = False):
    print(f"\n=== [lambda_sweep] Partial Quadrature Damping Sensitivity (sanity={sanity}) ===", flush=True)
    mx_tr, my_tr, mx_val, my_val, mx_te, my_te = make_motion_freq_dataset()
    tr_l = DataLoader(TensorDataset(mx_tr, my_tr), batch_size=32, shuffle=True)
    val_l = DataLoader(TensorDataset(mx_val, my_val), batch_size=64, shuffle=False)
    te_l = DataLoader(TensorDataset(mx_te, my_te), batch_size=64, shuffle=False)

    lambdas = [0.0, 0.5] if sanity else [0.0, 0.25, 0.5, 0.75, 1.0]
    seeds = (42,) if sanity else (42, 43, 44)
    epochs = 1 if sanity else 12
    out = {} if sanity else load_json("lambda_sweep")

    for lam in lambdas:
        lk = f"{lam:.2f}"
        if not sanity and lk in out and len(out[lk].get("runs", [])) >= len(seeds):
            continue
        runs = []
        for s in seeds:
            torch.manual_seed(s)
            np.random.seed(s)
            mod = DeepSpikingResNet(in_channels=2, channels=16, num_classes=8, depth=8, timesteps=16, neuron_type="hybrid_50", pool_size=2, damping_lambda=lam).to(DEVICE)
            mod, bv = train_2d(mod, tr_l, val_l, timesteps=16, epochs=epochs, sanity=sanity)
            ta = eval_2d(mod, te_l, timesteps=16, max_batches=3 if sanity else 0)
            runs.append({"seed": s, "val_acc": bv, "test_acc": ta})
        out[lk] = {"lambda": lam, "test_acc_mean": float(np.mean([r["test_acc"] for r in runs])), "test_acc_std": float(np.std([r["test_acc"] for r in runs])), "runs": runs}
        print(f"  lambda={lk}: {out[lk]['test_acc_mean']:.2f}±{out[lk]['test_acc_std']:.2f}%", flush=True)
        if not sanity:
            save_json("lambda_sweep", out)


def run_omega_zero_ablation(sanity: bool = False, offline_sanity: bool = False):
    print(f"\n=== [omega_zero_ablation] Pure RF omega_c=0 Control on D=12 & Static T=4 (sanity={sanity}) ===", flush=True)
    mx_tr, my_tr, mx_val, my_val, mx_te, my_te = make_motion_freq_dataset()
    tr_l = DataLoader(TensorDataset(mx_tr, my_tr), batch_size=32, shuffle=True)
    val_l = DataLoader(TensorDataset(mx_val, my_val), batch_size=64, shuffle=False)
    te_l = DataLoader(TensorDataset(mx_te, my_te), batch_size=64, shuffle=False)

    if sanity and offline_sanity:
        g = torch.Generator().manual_seed(42)
        s_tr_ds = TensorDataset(torch.randn(64, 1, 28, 28, generator=g), torch.arange(64) % 10)
        s_val_ds = TensorDataset(torch.randn(32, 1, 28, 28, generator=g), torch.arange(32) % 10)
        s_te_ds = TensorDataset(torch.randn(32, 1, 28, 28, generator=g), torch.arange(32) % 10)
    else:
        s_tr_ds, s_val_ds, s_te_ds = load_mnist_full_t4()
    s_tr = DataLoader(s_tr_ds, batch_size=256, shuffle=True)
    s_val = DataLoader(s_val_ds, batch_size=256, shuffle=False)
    s_te = DataLoader(s_te_ds, batch_size=256, shuffle=False)

    variants = ["rf_w0_frozen", "hybrid_50"] if sanity else ["rf_w0_frozen", "rf_w0_learn", "hybrid_50", "rf_nospatial"]
    seeds = (42,) if sanity else (42, 43, 44)
    out = {} if sanity else load_json("omega_zero_ablation")

    for nt in variants:
        if not sanity and nt in out and len(out[nt].get("runs", [])) >= len(seeds):
            continue
        runs = []
        for s in seeds:
            torch.manual_seed(s)
            np.random.seed(s)
            m_d12 = DeepSpikingResNet(in_channels=2, channels=16, num_classes=8, depth=12, timesteps=16, neuron_type=nt, pool_size=2).to(DEVICE)
            m_d12, _ = train_2d(m_d12, tr_l, val_l, timesteps=16, epochs=1 if sanity else 12, sanity=sanity)
            acc_d12 = eval_2d(m_d12, te_l, timesteps=16, max_batches=3 if sanity else 0)
            em_d12 = measure_energy(m_d12, mx_te[:16].permute(1, 0, 2, 3, 4))

            m_st = DeepSpikingResNet(in_channels=1, channels=16, num_classes=10, depth=8, timesteps=4, neuron_type=nt, pool_size=2).to(DEVICE)
            m_st, _ = train_2d(m_st, s_tr, s_val, timesteps=4, epochs=1 if sanity else 10, expand_static=True, sanity=sanity)
            acc_st = eval_2d(m_st, s_te, timesteps=4, expand_static=True, max_batches=3 if sanity else 0)
            runs.append({"seed": s, "d12_acc": acc_d12, "d12_uj": em_d12["total_uj"], "static_t4_acc": acc_st})
        out[nt] = {
            "d12_acc_mean": float(np.mean([r["d12_acc"] for r in runs])),
            "d12_acc_std": float(np.std([r["d12_acc"] for r in runs])),
            "d12_uj_mean": float(np.mean([r["d12_uj"] for r in runs])),
            "static_t4_acc_mean": float(np.mean([r["static_t4_acc"] for r in runs])),
            "static_t4_acc_std": float(np.std([r["static_t4_acc"] for r in runs])),
            "runs": runs,
        }
        print(f"  {nt:<12}: D12={out[nt]['d12_acc_mean']:.2f}% ({out[nt]['d12_uj_mean']:.2f}uJ), Static={out[nt]['static_t4_acc_mean']:.2f}%", flush=True)
        if not sanity:
            save_json("omega_zero_ablation", out)


def run_detached_reset(sanity: bool = False, offline_sanity: bool = False):
    print(f"\n=== [detached_reset] Coupled vs Detached v-Reset on D=12 & SHD (sanity={sanity}) ===", flush=True)
    mx_tr, my_tr, mx_val, my_val, mx_te, my_te = make_motion_freq_dataset()
    tr_l = DataLoader(TensorDataset(mx_tr, my_tr), batch_size=32, shuffle=True)
    val_l = DataLoader(TensorDataset(mx_val, my_val), batch_size=64, shuffle=False)
    te_l = DataLoader(TensorDataset(mx_te, my_te), batch_size=64, shuffle=False)

    if sanity and offline_sanity:
        g = torch.Generator().manual_seed(42)
        sx_tr, sy_tr = (torch.rand(64, 100, 140, generator=g) > 0.9).float(), torch.arange(64) % 20
        sx_val, sy_val = (torch.rand(32, 100, 140, generator=g) > 0.9).float(), torch.arange(32) % 20
        sx_te, sy_te = (torch.rand(32, 100, 140, generator=g) > 0.9).float(), torch.arange(32) % 20
    else:
        (sx_tr, sy_tr), (sx_val, sy_val), (sx_te, sy_te), _ = load_shd_data(speaker_disjoint=False)
    str_l = DataLoader(TensorDataset(sx_tr, sy_tr), batch_size=256, shuffle=True)
    sval_l = DataLoader(TensorDataset(sx_val, sy_val), batch_size=256, shuffle=False)
    ste_l = DataLoader(TensorDataset(sx_te, sy_te), batch_size=256, shuffle=False)

    seeds = (42,) if sanity else (42, 43, 44)
    out = {} if sanity else load_json("detached_reset")
    max_b = 3 if sanity else 0

    for dr in (False, True):
        key = "detached" if dr else "coupled"
        if not sanity and key in out and len(out[key].get("runs", [])) >= len(seeds):
            continue
        runs = []
        for s in seeds:
            torch.manual_seed(s)
            np.random.seed(s)
            m2d = DeepSpikingResNet(in_channels=2, channels=16, num_classes=8, depth=12, timesteps=16, neuron_type="hybrid_50", pool_size=2, detach_reset=dr).to(DEVICE)
            m2d, _ = train_2d(m2d, tr_l, val_l, timesteps=16, epochs=1 if sanity else 12, sanity=sanity)
            d12_acc = eval_2d(m2d, te_l, timesteps=16, max_batches=max_b)

            mshd = SpikingSHDNet(in_channels=140, hidden_dim=128, num_classes=20, depth=3, neuron_type="hybrid_50", readout_mode="iq_envelope", detach_reset=dr).to(DEVICE)
            opt = torch.optim.AdamW(mshd.parameters(), lr=4e-3, weight_decay=1e-4)
            ep_shd = 1 if sanity else 20
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_shd)
            bv, bs = -1.0, None
            for _ in range(ep_shd):
                mshd.train()
                for b_idx, (xb, yb) in enumerate(str_l):
                    if max_b and b_idx >= max_b:
                        break
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    opt.zero_grad()
                    F.cross_entropy(mshd(xb.permute(1, 0, 2)), yb).backward()
                    torch.nn.utils.clip_grad_norm_(mshd.parameters(), 1.0)
                    opt.step()
                sched.step()
                mshd.eval()
                with torch.no_grad():
                    c, tot = 0, 0
                    for b_idx, (xb, yb) in enumerate(sval_l):
                        if max_b and b_idx >= max_b:
                            break
                        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                        c += int((mshd(xb.permute(1, 0, 2)).argmax(1) == yb).sum().item())
                        tot += yb.size(0)
                    va = 100.0 * c / max(tot, 1)
                if va >= bv:
                    bv, bs = va, copy.deepcopy(mshd.state_dict())
            mshd.load_state_dict(bs)
            mshd.eval()
            with torch.no_grad():
                c, tot = 0, 0
                for b_idx, (xb, yb) in enumerate(ste_l):
                    if max_b and b_idx >= max_b:
                        break
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    c += int((mshd(xb.permute(1, 0, 2)).argmax(1) == yb).sum().item())
                    tot += yb.size(0)
                shd_acc = 100.0 * c / max(tot, 1)
            runs.append({"seed": s, "d12_acc": d12_acc, "shd_acc": shd_acc})
        out[key] = {
            "d12_acc_mean": float(np.mean([r["d12_acc"] for r in runs])),
            "d12_acc_std": float(np.std([r["d12_acc"] for r in runs])),
            "shd_acc_mean": float(np.mean([r["shd_acc"] for r in runs])),
            "shd_acc_std": float(np.std([r["shd_acc"] for r in runs])),
            "runs": runs,
        }
        print(f"  {key:<10}: D12={out[key]['d12_acc_mean']:.2f}%, SHD={out[key]['shd_acc_mean']:.2f}%", flush=True)
        if not sanity:
            save_json("detached_reset", out)


def run_brf_tuning(sanity: bool = False):
    print(f"\n=== [brf_tuning] 6-Config BRF Hyperparameter Sweep on D=12 (sanity={sanity}) ===", flush=True)
    mx_tr, my_tr, mx_val, my_val, mx_te, my_te = make_motion_freq_dataset()
    tr_l = DataLoader(TensorDataset(mx_tr, my_tr), batch_size=32, shuffle=True)
    val_l = DataLoader(TensorDataset(mx_val, my_val), batch_size=64, shuffle=False)
    te_l = DataLoader(TensorDataset(mx_te, my_te), batch_size=64, shuffle=False)

    cfgs = [
        ("default_q0.5-0.95_b0.2-2.0", {"q_decay_range": (0.5, 0.95), "b_offset_range": (0.2, 2.0)}),
        ("lowq_q0.1-0.5_b0.2-2.0", {"q_decay_range": (0.1, 0.5), "b_offset_range": (0.2, 2.0)}),
        ("tinyq_q0.0-0.2_b0.2-2.0", {"q_decay_range": (0.0, 0.2), "b_offset_range": (0.2, 2.0)}),
        ("default_q0.5-0.95_b0.05-0.5", {"q_decay_range": (0.5, 0.95), "b_offset_range": (0.05, 0.5)}),
        ("lowq_q0.1-0.5_b0.05-0.5", {"q_decay_range": (0.1, 0.5), "b_offset_range": (0.05, 0.5)}),
        ("tinyq_q0.0-0.2_b0.05-0.5", {"q_decay_range": (0.0, 0.2), "b_offset_range": (0.05, 0.5)}),
    ]
    if sanity:
        cfgs = cfgs[:2]
    seeds = (42,) if sanity else (42, 43, 44)
    epochs = 1 if sanity else 12
    out = {} if sanity else load_json("brf_tuning")

    for name, bkw in cfgs:
        if not sanity and name in out and len(out[name].get("runs", [])) >= len(seeds):
            continue
        runs = []
        for s in seeds:
            torch.manual_seed(s)
            np.random.seed(s)
            mod = DeepSpikingResNet(in_channels=2, channels=16, num_classes=8, depth=12, timesteps=16, neuron_type="brf", pool_size=2, brf_kwargs=bkw).to(DEVICE)
            mod, bv = train_2d(mod, tr_l, val_l, timesteps=16, epochs=epochs, sanity=sanity)
            ta = eval_2d(mod, te_l, timesteps=16, max_batches=3 if sanity else 0)
            with torch.no_grad():
                _, taps = mod.forward_with_intermediates(mx_te[:32].permute(1, 0, 2, 3, 4).to(DEVICE), tap_layers=(1, 12))
            runs.append({"seed": s, "val_acc": bv, "test_acc": ta, "fr_l1": float(taps[1].mean().item()), "fr_l12": float(taps[12].mean().item())})
        out[name] = {
            "test_acc_mean": float(np.mean([r["test_acc"] for r in runs])),
            "test_acc_std": float(np.std([r["test_acc"] for r in runs])),
            "fr_l12_mean": float(np.mean([r["fr_l12"] for r in runs])),
            "runs": runs,
        }
        print(f"  {name:<28}: acc={out[name]['test_acc_mean']:.2f}±{out[name]['test_acc_std']:.2f}% FR12={out[name]['fr_l12_mean']:.3f}", flush=True)
        if not sanity:
            save_json("brf_tuning", out)


def run_flicker_5seed(sanity: bool = False):
    print(f"\n=== [flicker_5seed] 5-Seed Flicker Sweep (sanity={sanity}) ===", flush=True)
    mx_tr, my_tr, mx_val, my_val, mx_te, my_te = make_motion_freq_dataset()
    tr_l = DataLoader(TensorDataset(mx_tr, my_tr), batch_size=32, shuffle=True)
    val_l = DataLoader(TensorDataset(mx_val, my_val), batch_size=64, shuffle=False)
    te_l = DataLoader(TensorDataset(mx_te, my_te), batch_size=64, shuffle=False)

    amps = [0.0, 0.25] if sanity else [0.0, 0.1, 0.25, 0.5]
    seeds = (42, 43) if sanity else (42, 43, 44, 45, 46)
    epochs = 1 if sanity else 15
    t_idx = torch.arange(16, dtype=torch.float32).view(1, 16, 1, 1, 1)
    out = {} if sanity else load_json("flicker_5seed")

    for nt in ("lif", "hybrid_50", "rf_nospatial"):
        if not sanity and nt in out and len(out[nt].get("runs", [])) >= len(seeds):
            continue
        runs = []
        for s in seeds:
            torch.manual_seed(s)
            np.random.seed(s)
            mod = DeepSpikingResNet(in_channels=2, channels=16, num_classes=8, depth=8, timesteps=16, neuron_type=nt, pool_size=2).to(DEVICE)
            mod, _ = train_2d(mod, tr_l, val_l, timesteps=16, epochs=epochs, sanity=sanity)
            entry = {"seed": s, "amps": {}, "notched_amps": {}}
            for amp in amps:
                if amp == 0.0:
                    acc = eval_2d(mod, te_l, timesteps=16, max_batches=3 if sanity else 0)
                else:
                    te_flk = DataLoader(TensorDataset(mx_te + amp * torch.sin(1.25 * t_idx), my_te), batch_size=64)
                    acc = eval_2d(mod, te_flk, timesteps=16, max_batches=3 if sanity else 0)
                    if nt in ("hybrid_50", "rf_nospatial"):
                        hooks, _, _ = register_omega_band_knockout(mod, 0.95, 1.55)
                        entry["notched_amps"][str(amp)] = eval_2d(mod, te_flk, timesteps=16, max_batches=3 if sanity else 0)
                        for h in hooks:
                            h.remove()
                entry["amps"][str(amp)] = acc
            runs.append(entry)
        out[nt] = {
            "summary": {str(a): {"mean": float(np.mean([r["amps"][str(a)] for r in runs])), "std": float(np.std([r["amps"][str(a)] for r in runs]))} for a in amps},
            "runs": runs,
        }
        print(f"  {nt:<12}: " + ", ".join(f"a={a}:{out[nt]['summary'][str(a)]['mean']:.2f}±{out[nt]['summary'][str(a)]['std']:.2f}" for a in amps), flush=True)
        if not sanity:
            save_json("flicker_5seed", out)


def run_hybrid50_psmnist(sanity: bool = False, offline_sanity: bool = False):
    print(f"\n=== [hybrid50_psmnist] 3-Seed PS-MNIST T=98 (sanity={sanity}) ===", flush=True)
    if sanity and offline_sanity:
        g = torch.Generator().manual_seed(42)
        tr_ds = TensorDataset(torch.randn(64, 98, 8, generator=g), torch.arange(64) % 10)
        val_ds = TensorDataset(torch.randn(32, 98, 8, generator=g), torch.arange(32) % 10)
        te_ds = TensorDataset(torch.randn(32, 98, 8, generator=g), torch.arange(32) % 10)
    else:
        tr_ds, val_ds, te_ds = load_psmnist_data()
    tr_l = DataLoader(tr_ds, batch_size=256, shuffle=True)
    val_l = DataLoader(val_ds, batch_size=256, shuffle=False)
    te_l = DataLoader(te_ds, batch_size=256, shuffle=False)

    configs = [("lif_mean", "lif", "mean"), ("hybrid_50_iq", "hybrid_50", "iq_envelope")] if sanity else [
        ("lif_mean", "lif", "mean"),
        ("twostate_mean", "twostate", "mean"),
        ("rf_iq", "rf_nospatial", "iq_envelope"),
        ("hybrid_50_iq", "hybrid_50", "iq_envelope"),
        ("hybrid_50_iq_ab", "hybrid_50", "iq_alphabeta"),
    ]
    seeds = (42,) if sanity else (42, 43, 44)
    epochs = 1 if sanity else 10
    max_b = 3 if sanity else 0
    out = {} if sanity else load_json("hybrid50_psmnist")

    for name, nt, rm in configs:
        if not sanity and name in out and len(out[name].get("runs", [])) >= len(seeds):
            continue
        runs = []
        for s in seeds:
            torch.manual_seed(s)
            np.random.seed(s)
            mod = SpikingSHDNet(in_channels=8, hidden_dim=64, num_classes=10, depth=2, num_chunks=98, neuron_type=nt, readout_mode=rm).to(DEVICE)
            opt = torch.optim.AdamW(mod.parameters(), lr=4e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
            bv, bs = -1.0, None
            for _ in range(epochs):
                mod.train()
                for b_idx, (xb, yb) in enumerate(tr_l):
                    if max_b and b_idx >= max_b:
                        break
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    opt.zero_grad()
                    F.cross_entropy(mod(xb.permute(1, 0, 2)), yb).backward()
                    torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                    opt.step()
                sched.step()
                mod.eval()
                with torch.no_grad():
                    c, tot = 0, 0
                    for b_idx, (xb, yb) in enumerate(val_l):
                        if max_b and b_idx >= max_b:
                            break
                        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                        c += int((mod(xb.permute(1, 0, 2)).argmax(1) == yb).sum().item())
                        tot += yb.size(0)
                    va = 100.0 * c / max(tot, 1)
                if va >= bv:
                    bv, bs = va, copy.deepcopy(mod.state_dict())
            mod.load_state_dict(bs)
            mod.eval()
            shifts = {}
            with torch.no_grad():
                for dt in (0, 2, 4, 8):
                    c, tot = 0, 0
                    for b_idx, (xb, yb) in enumerate(te_l):
                        if max_b and b_idx >= max_b:
                            break
                        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                        if dt > 0:
                            xb = _causal_shift(xb, dt, dim=1)
                        c += int((mod(xb.permute(1, 0, 2)).argmax(1) == yb).sum().item())
                        tot += yb.size(0)
                    shifts[f"shift_{dt}"] = 100.0 * c / max(tot, 1)
            runs.append({"seed": s, "val_acc": bv, "ro_params": sum(p.numel() for p in mod.classifier.parameters()), **shifts})
        out[name] = {"ro_params": runs[0]["ro_params"], "shift_0_mean": float(np.mean([r["shift_0"] for r in runs])), "shift_8_mean": float(np.mean([r["shift_8"] for r in runs])), "runs": runs}
        print(f"  {name:<16}: s0={out[name]['shift_0_mean']:.2f}% s8={out[name]['shift_8_mean']:.2f}%", flush=True)
        if not sanity:
            save_json("hybrid50_psmnist", out)


def run_hybrid50_retention(sanity: bool = False):
    print(f"\n=== [hybrid50_retention] L=2..16 Spectral Retention Probe (sanity={sanity}) ===", flush=True)
    depths = [2, 4] if sanity else [2, 4, 8, 12, 16]
    variants = ["lif", "twostate", "hybrid_50", "rf_nospatial", "maxformer"]
    seeds = (42,) if sanity else (42, 43, 44)
    out = {} if sanity else load_json("hybrid50_retention")

    for nt in variants:
        out.setdefault(nt, {})
        for L in depths:
            lk = str(L)
            if not sanity and lk in out[nt]:
                continue
            r_temps, frs = [], []
            for s in seeds:
                torch.manual_seed(s)
                t = torch.arange(32, dtype=torch.float32).view(32, 1, 1, 1, 1)
                x_probe = (torch.sin(1.8 * t) + 0.5 * torch.randn(32, 4, 2, 16, 16)).to(DEVICE)
                mod = DeepSpikingResNet(in_channels=2, channels=16, num_classes=8, depth=L, timesteps=32, neuron_type=nt).to(DEVICE)
                mod.train()
                with torch.no_grad():
                    _, taps = mod.forward_with_intermediates(x_probe, tap_layers=(1, L))
                _, p1 = compute_temporal_power_spectrum(taps[1], remove_dc=True)
                freqs, pL = compute_temporal_power_spectrum(taps[L], remove_dc=True)
                b1 = compute_band_energies(freqs, p1)
                bL = compute_band_energies(freqs, pL)
                r_temps.append(float(bL["R_high_low"] / max(b1["R_high_low"], 1e-8)))
                frs.append(float(taps[L].mean().item()))
            out[nt][lk] = {"r_temp_mean": float(np.mean(r_temps)), "r_temp_std": float(np.std(r_temps)), "fr_mean": float(np.mean(frs))}
            print(f"  {nt:<12} L={L:<2}: R_temp={out[nt][lk]['r_temp_mean']:.3f} FR={out[nt][lk]['fr_mean']:.3f}", flush=True)
        if not sanity:
            save_json("hybrid50_retention", out)


def run_nmnist_fix(sanity: bool = False, offline_sanity: bool = False):
    print(f"\n=== [nmnist_fix] Full N-MNIST 54k/6k/10k (sanity={sanity}) ===", flush=True)
    tr_ds, val_ds, te_ds = load_nmnist_full(synthetic_for_test=(sanity and offline_sanity))
    tr_l = DataLoader(tr_ds, batch_size=128, shuffle=True, pin_memory=(DEVICE.type == "cuda"))
    val_l = DataLoader(val_ds, batch_size=128, shuffle=False, pin_memory=(DEVICE.type == "cuda"))
    te_l = DataLoader(te_ds, batch_size=128, shuffle=False, pin_memory=(DEVICE.type == "cuda"))
    x_en = next(iter(te_l))[0][:16].permute(1, 0, 2, 3, 4)

    variants = ["lif", "hybrid_50"] if sanity else ["lif", "hybrid_stage", "hybrid_50", "rf_nospatial"]
    seeds = (42,) if sanity else (_SEED_OVERRIDE if _SEED_OVERRIDE is not None else (42, 43, 44))
    epochs = 1 if sanity else 10
    out = {} if sanity else load_json("nmnist_fix")

    for nt in variants:
        existing_runs = [] if sanity else list(out.get(nt, {}).get("runs", []))
        done_seeds = {r["seed"] for r in existing_runs}
        if not sanity and len(done_seeds) >= len(seeds):
            continue
        runs = existing_runs
        for s in seeds:
            if s in done_seeds:
                continue
            torch.manual_seed(s)
            np.random.seed(s)
            t0 = time.time()
            mod = DeepSpikingResNet(in_channels=2, channels=32, num_classes=10, depth=8, timesteps=16, neuron_type=nt, pool_size=2, downsample=True).to(DEVICE)
            mod, bv = train_2d(mod, tr_l, val_l, timesteps=16, epochs=epochs, sanity=sanity)
            ta = eval_2d(mod, te_l, timesteps=16, max_batches=3 if sanity else 0)
            # Shift-4 and flicker stress on test set for separation near 99% ceiling
            x_te_all, y_te_all = te_ds.tensors if hasattr(te_ds, "tensors") else (torch.stack([te_ds[i][0] for i in range(len(te_ds))]), torch.tensor([te_ds[i][1] for i in range(len(te_ds))]))
            shf_l = DataLoader(TensorDataset(_causal_shift(x_te_all, 4, dim=1), y_te_all), batch_size=128)
            shift4 = eval_2d(mod, shf_l, timesteps=16, max_batches=3 if sanity else 0)
            t_idx = torch.arange(16, dtype=torch.float32).view(1, 16, 1, 1, 1)
            pos_n = x_te_all[x_te_all > 0]
            amp_s = max(float(pos_n.std().item()) if pos_n.numel() > 1 else 1.0, 1e-6)
            flk_l = DataLoader(TensorDataset(torch.clamp(x_te_all + 0.25 * amp_s * torch.sin(1.25 * t_idx), min=0.0), y_te_all), batch_size=128)
            flk25 = eval_2d(mod, flk_l, timesteps=16, max_batches=3 if sanity else 0)
            em = measure_energy(mod, x_en)
            runs.append({"seed": s, "val_acc": bv, "test_acc": ta, "shift_4": shift4, "flicker_rel_0.25": flk25, "time_s": time.time() - t0, **em})
            print(f"  N-MNIST {nt:<12} s={s}: test={ta:.2f}% sh4={shift4:.2f}% flk={flk25:.2f}% tot={em['total_uj']:.2f}uJ ({time.time()-t0:.1f}s)", flush=True)
            out[nt] = {
                "test_acc_mean": float(np.mean([r["test_acc"] for r in runs])),
                "test_acc_std": float(np.std([r["test_acc"] for r in runs])),
                "shift_4_mean": float(np.mean([r["shift_4"] for r in runs])),
                "flicker_rel_0.25_mean": float(np.mean([r["flicker_rel_0.25"] for r in runs])),
                "total_uj_mean": float(np.mean([r["total_uj"] for r in runs])),
                "runs": runs,
            }
            if not sanity:
                save_json("nmnist_fix", out)


def run_motion_freq_v2_energy(sanity: bool = False):
    """Re-run Motion-Freq D=2..12 and D=8 p_RF Pareto under unified v2 10pJ EnergyMeter."""
    print(f"\n=== [motion_freq_v2_energy] Unified v2 Energy D=2..12 & p_RF Pareto (sanity={sanity}) ===", flush=True)
    _mf_tr = make_motion_freq_dataset(n_per_class=4 if sanity else 100, seed=42)
    _mf_val = make_motion_freq_dataset(n_per_class=2 if sanity else 20, seed=99)
    _mf_te = make_motion_freq_dataset(n_per_class=2 if sanity else 20, seed=123)
    x_tr, y_tr = _mf_tr[0], _mf_tr[1]
    x_val, y_val = _mf_val[0], _mf_val[1]
    x_te, y_te = _mf_te[0], _mf_te[1]
    tr_l = DataLoader(TensorDataset(x_tr, y_tr), batch_size=32, shuffle=True)
    val_l = DataLoader(TensorDataset(x_val, y_val), batch_size=32, shuffle=False)
    te_l = DataLoader(TensorDataset(x_te, y_te), batch_size=32, shuffle=False)
    x_en = x_te[:16].permute(1, 0, 2, 3, 4)

    depths = [4] if sanity else [2, 4, 8, 12]
    variants = ["lif", "hybrid_50"] if sanity else ["lif", "brf", "hybrid_stage", "hybrid_50", "rf_nospatial"]
    prf_sweep = [] if sanity else ["hybrid_25", "hybrid_75"]
    seeds = (42,) if sanity else (42, 43, 44)
    epochs = 1 if sanity else 12
    out = {} if sanity else load_json("motion_freq_v2_energy")

    # Depth scaling D=2..12
    for nt in variants:
        out.setdefault(nt, {})
        for d in depths:
            dk = str(d)
            existing_runs = [] if sanity else list(out[nt].get(dk, {}).get("runs", []))
            done_seeds = {r["seed"] for r in existing_runs}
            if not sanity and len(done_seeds) >= len(seeds):
                continue
            runs = existing_runs
            for s in seeds:
                if s in done_seeds:
                    continue
                torch.manual_seed(s)
                mod = DeepSpikingResNet(in_channels=2, channels=16, num_classes=8, depth=d, timesteps=16, neuron_type=nt, pool_size=2).to(DEVICE)
                mod, bv = train_2d(mod, tr_l, val_l, timesteps=16, epochs=epochs, sanity=sanity)
                ta = eval_2d(mod, te_l, timesteps=16, max_batches=3 if sanity else 0)
                em = measure_energy(mod, x_en)
                runs.append({"seed": s, "val_acc": bv, "test_acc": ta, **em})
                out[nt][dk] = {
                    "test_acc_mean": float(np.mean([r["test_acc"] for r in runs])),
                    "test_acc_std": float(np.std([r["test_acc"] for r in runs])),
                    "total_uj_mean": float(np.mean([r["total_uj"] for r in runs])),
                    "sram_uj_mean": float(np.mean([r["sram_uj"] for r in runs])),
                    "eer_total_mean": float(np.mean([r["eer_total"] for r in runs])),
                    "runs": runs,
                }
                if not sanity:
                    save_json("motion_freq_v2_energy", out)
            print(f"  MF-v2 {nt:<12} D={d}: acc={out[nt][dk]['test_acc_mean']:.2f}% tot={out[nt][dk]['total_uj_mean']:.2f}uJ", flush=True)

    # Extra p_RF sweep at D=8
    for nt in prf_sweep:
        out.setdefault(nt, {})
        dk = "8"
        existing_runs = [] if sanity else list(out[nt].get(dk, {}).get("runs", []))
        done_seeds = {r["seed"] for r in existing_runs}
        if not sanity and len(done_seeds) >= len(seeds):
            continue
        runs = existing_runs
        for s in seeds:
            if s in done_seeds:
                continue
            torch.manual_seed(s)
            mod = DeepSpikingResNet(in_channels=2, channels=16, num_classes=8, depth=8, timesteps=16, neuron_type=nt, pool_size=2).to(DEVICE)
            mod, bv = train_2d(mod, tr_l, val_l, timesteps=16, epochs=epochs, sanity=sanity)
            ta = eval_2d(mod, te_l, timesteps=16, max_batches=3 if sanity else 0)
            em = measure_energy(mod, x_en)
            runs.append({"seed": s, "val_acc": bv, "test_acc": ta, **em})
            out[nt][dk] = {
                "test_acc_mean": float(np.mean([r["test_acc"] for r in runs])),
                "test_acc_std": float(np.std([r["test_acc"] for r in runs])),
                "total_uj_mean": float(np.mean([r["total_uj"] for r in runs])),
                "sram_uj_mean": float(np.mean([r["sram_uj"] for r in runs])),
                "eer_total_mean": float(np.mean([r["eer_total"] for r in runs])),
                "runs": runs,
            }
            if not sanity:
                save_json("motion_freq_v2_energy", out)
        print(f"  MF-v2 {nt:<12} D=8: acc={out[nt][dk]['test_acc_mean']:.2f}% tot={out[nt][dk]['total_uj_mean']:.2f}uJ", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["ALL"])
    parser.add_argument("--sanity", action="store_true")
    parser.add_argument("--offline-sanity", action="store_true")
    parser.add_argument("--seeds", type=str, default="")
    parser.add_argument("--shard-tag", type=str, default="")
    parser.add_argument("--skip-norec", action="store_true")
    parser.add_argument("--cwru-variant", type=str, default="")
    args = parser.parse_args()

    global _SEED_OVERRIDE, _SHARD_TAG, _SKIP_NOREC, _CWRU_VARIANT
    if args.seeds:
        _SEED_OVERRIDE = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    _SHARD_TAG = args.shard_tag.strip()
    _SKIP_NOREC = bool(args.skip_norec)
    _CWRU_VARIANT = args.cwru_variant.strip()

    tasks = ALL_TASKS if "ALL" in args.tasks else args.tasks
    print(f"Running v2 tasks={tasks} sanity={args.sanity} offline_sanity={args.offline_sanity} device={DEVICE}", flush=True)

    dispatch = {
        "lif_abs_vmem_shd": lambda: run_lif_abs_vmem_shd(args.sanity, args.offline_sanity),
        "shd_v2": lambda: run_shd_v2(args.sanity, args.offline_sanity),
        "dvs_gesture": lambda: run_dvs_gesture(args.sanity, args.offline_sanity),
        "mnist_full_t4": lambda: run_mnist_full_t4(args.sanity, args.offline_sanity),
        "cifar10_t4": lambda: run_cifar10_t4(args.sanity, args.offline_sanity),
        "lambda_sweep": lambda: run_lambda_sweep(args.sanity),
        "omega_zero_ablation": lambda: run_omega_zero_ablation(args.sanity, args.offline_sanity),
        "detached_reset": lambda: run_detached_reset(args.sanity, args.offline_sanity),
        "brf_tuning": lambda: run_brf_tuning(args.sanity),
        "flicker_5seed": lambda: run_flicker_5seed(args.sanity),
        "hybrid50_psmnist": lambda: run_hybrid50_psmnist(args.sanity, args.offline_sanity),
        "hybrid50_retention": lambda: run_hybrid50_retention(args.sanity),
        "nmnist_fix": lambda: run_nmnist_fix(args.sanity, args.offline_sanity),
        "motion_freq_v2_energy": lambda: run_motion_freq_v2_energy(args.sanity),
        "shd_v2_terminal_check": lambda: run_shd_v2_terminal_check(args.sanity, args.offline_sanity),
        "cwru": lambda: run_cwru_suite(args.sanity, args.offline_sanity),
    }
    for t in tasks:
        if t not in dispatch:
            raise ValueError(f"Unknown task '{t}'. Valid: {ALL_TASKS}")
        dispatch[t]()

    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    if DEVICE.type == "cuda":
        alloc_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
        res_gb = torch.cuda.max_memory_reserved() / (1024.0 ** 3)
        tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
        print(
            f"[RESOURCE] Peak VRAM: {alloc_gb:.2f} GiB alloc / {res_gb:.2f} GiB reserved "
            f"of {tot_gb:.2f} GiB ({100.0 * alloc_gb / max(tot_gb, 1e-6):.1f}%) | "
            f"Peak RSS RAM: {rss_gb:.2f} GiB | GradScaler skips: {_AMP_STATS['skips']}/{_AMP_STATS['steps']}",
            flush=True,
        )
    else:
        print(f"[RESOURCE] Peak RSS RAM: {rss_gb:.2f} GiB (CPU)", flush=True)


if __name__ == "__main__":
    main()
