"""Exp 6D: Zero-Training Eval-Only Diagnostics on Saved Checkpoints.

1. Branch zero-out causal ablation on saved HybridRFNode checkpoints
   applied AFTER readout_bn (right before model.classifier) to avoid OOD BN bias,
   alongside a random-50% channel drop control (averaged over 5 masks).
2. Learned (rho, omega) pole spectrum extraction + horizon adaptation
   (mean |Delta rho|, mean |Delta omega| vs. exact initialization).
3. Exact Static CIFAR-10 T=4 E_w32 / E_w16 / E_w8 computed from trained v1 JSON
   (archive_v1_results/v2_cifar10_t4.json) without any untrained-weight profiling.
"""

import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

import rf_preserve as rp
import run_v2


def _exp_to_datakey(exp: str) -> str:
    if exp in ("shd", "shd_d2"):
        return "shd"
    if exp in ("dvs_d4", "dvs_d12", "dvs_sew_d12"):
        return "dvs"
    if exp == "nmnist_shift":
        return "nmnist"
    return exp


def _to_tensors(ds: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(ds, tuple) and len(ds) == 2 and torch.is_tensor(ds[0]):
        return ds[0], ds[1]
    if hasattr(ds, "tensors"):
        return ds.tensors[0], ds.tensors[1]
    xs = torch.stack([ds[i][0] for i in range(len(ds))], dim=0)
    ys = torch.tensor([ds[i][1] for i in range(len(ds))], dtype=torch.long)
    return xs, ys


def _get_last_hybrid_split(model: nn.Module) -> Tuple[int, int]:
    last_hyb: Optional[rp.HybridRFNode] = None
    for mod in model.modules():
        if isinstance(mod, rp.HybridRFNode):
            last_hyb = mod
    if last_hyb is None:
        raise ValueError("No HybridRFNode found in model")
    return int(last_hyb.n_dc), int(last_hyb.n_rf)


def _eval_classifier_drop(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    is_2d: bool,
    drop_indices: Optional[torch.Tensor] = None,
    batch_size: int = 128,
) -> float:
    """Evaluate accuracy with optional channel zeroing right before model.classifier (post-readout_bn)."""
    hook = None
    if drop_indices is not None:
        idx = drop_indices.to(x.device)

        def _pre_hook(mod: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
            feat = inputs[0].clone()
            feat[:, idx] = 0.0
            return (feat,) + inputs[1:]

        hook = model.classifier.register_forward_pre_hook(_pre_hook)

    try:
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for i in range(0, x.shape[0], batch_size):
                xb = x[i : i + batch_size].float()
                yb = y[i : i + batch_size]
                x_seq = xb.permute(1, 0, 2, 3, 4).contiguous() if is_2d else xb.permute(1, 0, 2).contiguous()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                    logits = model(x_seq)
                correct += int((logits.argmax(dim=-1) == yb).sum().item())
                total += int(yb.numel())
        return 100.0 * correct / max(1, total)
    finally:
        if hook is not None:
            hook.remove()


def run_branch_zero_out(device: torch.device) -> List[Dict[str, Any]]:
    targets = [
        ("cwru_cross", "hybrid_50_prf", 42),
        ("cwru_cross", "hybrid_25_prf", 42),
        ("cwru_cross", "hybrid_75_prf", 42),
        ("cwru_in", "hybrid_50_prf_64", 42),
        ("shd_d2", "hybrid_50_prf_v1_fr005", 42),
        ("psmnist", "hybrid_50_absdc", 42),
        ("dvs_d4", "hybrid_50", 42),
        ("dvs_d12", "hybrid_50", 42),
        ("dvs_sew_d12", "hybrid_50", 42),
        ("nmnist_shift", "hybrid_50__iq_alphabeta", 42),
    ]
    ds_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    results: List[Dict[str, Any]] = []

    for exp, variant, seed in targets:
        ckpt_path = f"results/checkpoints/{exp}__{variant}__s{seed}.pt"
        if not os.path.exists(ckpt_path):
            print(f"[6D-1] Missing checkpoint: {ckpt_path}", flush=True)
            continue

        ds_key = _exp_to_datakey(exp)
        if ds_key not in ds_cache:
            _, _, te_ds, _ = run_v2._DATA(ds_key)
            te_x, te_y = _to_tensors(te_ds)
            ds_cache[ds_key] = (te_x.to(device), te_y.to(device))
        te_x, te_y = ds_cache[ds_key]

        model, cfg = run_v2.build_model(exp, variant)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(device)

        n_dc, n_rf = _get_last_hybrid_split(model)
        c_total = n_dc + n_rf
        bs = min(int(cfg["batch_size"]), 256)
        is_2d = bool(cfg["is_2d"])

        acc_full = _eval_classifier_drop(model, te_x, te_y, is_2d, None, bs)
        acc_dc_only = _eval_classifier_drop(model, te_x, te_y, is_2d, torch.arange(n_dc, c_total), bs)
        acc_rf_only = _eval_classifier_drop(model, te_x, te_y, is_2d, torch.arange(0, n_dc), bs)

        rand_accs = []
        n_drop_rand = c_total // 2
        for mseed in range(5):
            g = torch.Generator().manual_seed(1000 + mseed)
            perm = torch.randperm(c_total, generator=g)[:n_drop_rand]
            rand_accs.append(_eval_classifier_drop(model, te_x, te_y, is_2d, perm, bs))
        acc_rand50 = float(np.mean(rand_accs))
        std_rand50 = float(np.std(rand_accs, ddof=1))

        row = {
            "exp": exp,
            "variant": variant,
            "seed": seed,
            "n_dc": n_dc,
            "n_rf": n_rf,
            "acc_full": round(acc_full, 2),
            "acc_dc_only": round(acc_dc_only, 2),
            "acc_rf_only": round(acc_rf_only, 2),
            "acc_rand50_mean": round(acc_rand50, 2),
            "acc_rand50_std": round(std_rand50, 2),
            "drop_rf_zeroed": round(acc_full - acc_dc_only, 2),
            "drop_dc_zeroed": round(acc_full - acc_rf_only, 2),
            "drop_rand50": round(acc_full - acc_rand50, 2),
        }
        print(
            f"[6D-1] {exp}/{variant} s{seed}: Full={acc_full:.2f}% | "
            f"DC-only={acc_dc_only:.2f}% | RF-only={acc_rf_only:.2f}% | "
            f"Rand50={acc_rand50:.2f}±{std_rand50:.2f}%",
            flush=True,
        )
        results.append(row)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return results


def _init_rho_omega(mod: nn.Module) -> Tuple[np.ndarray, np.ndarray]:
    """Exact initialization arrays matching rf_preserve.py."""
    c = int(mod.channels)
    rho0 = np.full(c, 0.1 + 0.85 / (1.0 + math.exp(-1.5)), dtype=np.float64)
    n_zero = int(round(c * float(getattr(mod, "omega_zero_frac", 0.0))))
    if n_zero > 0:
        freeze = bool(getattr(mod, "freeze_zero_omega", False))
        raw0 = np.empty(c, dtype=np.float64)
        raw0[:n_zero] = -10.0 if freeze else -4.0
        if c - n_zero > 0:
            raw0[n_zero:] = np.linspace(-2.5, 2.5, c - n_zero)
    else:
        raw0 = np.linspace(-2.5, 2.5, c)
    omega0 = math.pi / (1.0 + np.exp(-raw0))
    return rho0, omega0


def run_pole_spectrum_extraction() -> Dict[str, Any]:
    targets = [
        ("dvs_d4", "hybrid_50", 42, 16),
        ("dvs_d4", "rf_nospatial", 42, 16),
        ("dvs_d12", "hybrid_50", 42, 16),
        ("dvs_sew_d12", "hybrid_50", 42, 16),
        ("nmnist_shift", "hybrid_50__iq_alphabeta", 42, 16),
        ("psmnist", "hybrid_50_absdc", 42, 98),
        ("shd_d2", "hybrid_50_prf_v1_fr005", 42, 100),
        ("shd_d2", "prf", 42, 100),
        ("cwru_cross", "hybrid_50_prf", 42, 128),
        ("cwru_cross", "prf", 42, 128),
        ("cwru_cross", "rf_w0_frozen", 42, 128),
        ("cwru_cross", "rf_w0_learn", 42, 128),
    ]
    out: Dict[str, Any] = {}
    for exp, variant, seed, horizon_t in targets:
        ckpt_path = f"results/checkpoints/{exp}__{variant}__s{seed}.pt"
        if not os.path.exists(ckpt_path):
            continue
        model, _ = run_v2.build_model(exp, variant)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)

        layers = []
        drho_all, domega_all = [], []
        for name, mod in model.named_modules():
            if isinstance(mod, (rp.SpatioTemporalRFNode, rp.PRFNode, rp.ExactPolarBRFNode)):
                with torch.no_grad():
                    ar, ai = mod.get_rotation_coeffs()
                    ar = ar.reshape(-1).cpu().numpy()
                    ai = ai.reshape(-1).cpu().numpy()
                    rho = np.sqrt(ar ** 2 + ai ** 2)
                    omega = np.arctan2(ai, ar)
                rho0, omega0 = _init_rho_omega(mod)
                drho = np.abs(rho - rho0)
                domega = np.abs(omega - omega0)
                drho_all.append(drho)
                domega_all.append(domega)
                layers.append({
                    "layer": name,
                    "type": type(mod).__name__,
                    "n_channels": int(rho.size),
                    "rho": [round(float(x), 5) for x in rho],
                    "omega": [round(float(x), 5) for x in omega],
                    "rho_mean": round(float(np.mean(rho)), 4),
                    "mean_abs_drho": round(float(np.mean(drho)), 4),
                    "omega_mean": round(float(np.mean(omega)), 4),
                    "mean_abs_domega": round(float(np.mean(domega)), 4),
                })
        all_rho = np.concatenate([np.array(l["rho"]) for l in layers]) if layers else np.array([])
        all_omega = np.concatenate([np.array(l["omega"]) for l in layers]) if layers else np.array([])
        all_drho = np.concatenate(drho_all) if drho_all else np.array([])
        all_domega = np.concatenate(domega_all) if domega_all else np.array([])
        summary = {
            "horizon_T": horizon_t,
            "total_rf_channels": int(all_rho.size),
            "rho_mean": round(float(np.mean(all_rho)), 4) if all_rho.size else 0.0,
            "mean_abs_drho": round(float(np.mean(all_drho)), 4) if all_drho.size else 0.0,
            "omega_mean": round(float(np.mean(all_omega)), 4) if all_omega.size else 0.0,
            "mean_abs_domega": round(float(np.mean(all_domega)), 4) if all_domega.size else 0.0,
        }
        out[f"{exp}__{variant}__s{seed}"] = {"layers": layers, "summary": summary}
        print(
            f"[6D-2] T={horizon_t:<3} {exp}/{variant}: rho={summary['rho_mean']:.3f} "
            f"(|drho|={summary['mean_abs_drho']:.3f}) | "
            f"omega={summary['omega_mean']:.3f} (|domega|={summary['mean_abs_domega']:.3f})",
            flush=True,
        )
    return out


def compute_cifar10_trained_ew8() -> List[Dict[str, Any]]:
    """Exact arithmetic from trained v1 JSON (archive_v1_results/v2_cifar10_t4.json)."""
    v1_path = "archive_v1_results/v2_cifar10_t4.json"
    if not os.path.exists(v1_path):
        return []
    with open(v1_path) as f:
        d = json.load(f)

    rows: List[Dict[str, Any]] = []
    for variant in ["lif", "hybrid_25", "hybrid_stage", "hybrid_50", "rf_nospatial"]:
        if variant not in d:
            continue
        runs = d[variant]["runs"]
        accs, e_cs_l, e_w32_l, e_w16_l, e_w8_l, fr_l = [], [], [], [], [], []
        for r in runs:
            e_cs = float(r["total_uj"])
            sops_m = float(r["sops_millions"])
            syn_uj = float(r["synaptic_uj"])
            # synaptic_uj = (dense_macs * 4.6 + sops * 0.9) * 1e-6
            total_sops = sops_m * 1e6
            dense_macs = max(0.0, (syn_uj * 1e6 - total_sops * 0.9) / 4.6)
            weight_fetches = dense_macs + total_sops
            w32 = weight_fetches * 5.0 * 1e-6
            w16 = weight_fetches * 2.5 * 1e-6
            w8 = weight_fetches * 1.25 * 1e-6
            accs.append(float(r["test_acc"]))
            e_cs_l.append(e_cs)
            e_w32_l.append(e_cs + w32)
            e_w16_l.append(e_cs + w16)
            e_w8_l.append(e_cs + w8)
            fr_l.append(float(r["mean_fr"]))

        def ms(vals: List[float]) -> Tuple[float, float]:
            return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)

        acc_m, acc_s = ms(accs)
        ecs_m, ecs_s = ms(e_cs_l)
        ew32_m, ew32_s = ms(e_w32_l)
        ew16_m, ew16_s = ms(e_w16_l)
        ew8_m, ew8_s = ms(e_w8_l)
        row = {
            "variant": variant,
            "n_seeds": len(runs),
            "test_acc_mean": round(acc_m, 2),
            "test_acc_std": round(acc_s, 2),
            "e_cs_uj_mean": round(ecs_m, 2),
            "e_cs_uj_std": round(ecs_s, 2),
            "e_w32_uj_mean": round(ew32_m, 2),
            "e_w16_uj_mean": round(ew16_m, 2),
            "e_w8_uj_mean": round(ew8_m, 2),
            "e_w8_uj_std": round(ew8_s, 2),
            "mean_fr": round(float(np.mean(fr_l)), 4),
        }
        print(
            f"[6D-3] trained v1 cifar10_t4/{variant} (N={len(runs)}): "
            f"Acc={acc_m:.2f}±{acc_s:.2f}% | E_cs={ecs_m:.2f} | "
            f"E_w32={ew32_m:.2f} | E_w16={ew16_m:.2f} | E_w8={ew8_m:.2f}±{ew8_s:.2f} uJ",
            flush=True,
        )
        rows.append(row)
    return rows


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Exp 6D running on device={device}", flush=True)

    branch_zero_out = run_branch_zero_out(device)
    pole_spectra = run_pole_spectrum_extraction()
    cifar10_trained_ew8 = compute_cifar10_trained_ew8()

    out = {
        "elapsed_s": round(time.time() - t0, 2),
        "branch_zero_out": branch_zero_out,
        "pole_spectra": pole_spectra,
        "cifar10_trained_ew8": cifar10_trained_ew8,
    }
    os.makedirs("results", exist_ok=True)
    with open("results/exp6d_diagnostics.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results/exp6d_diagnostics.json in {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
