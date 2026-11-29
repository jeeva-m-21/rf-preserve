"""
Modal GPU Runner for RF-Preserve (scripts/modal_runner.py)

Usage:
  1. One-time auth:
       pip install modal && modal setup
  2. Sanity + DVS128-Gesture cache & scale check on L4:
       modal run scripts/modal_runner.py --stage sanity
  3. Batch 1 (quick wins & mechanistic gate in parallel on L4):
       modal run scripts/modal_runner.py --stage batch1
  4. Full 13-task suite in parallel on L4:
       modal run scripts/modal_runner.py --stage full
  5. Custom tasks (comma-separated):
       modal run scripts/modal_runner.py --tasks shd_v2,dvs_gesture
  6. Pull results locally:
       modal volume get rf-preserve-vol results/ ./results/
"""

import os
import subprocess
import time
import modal

app = modal.App("rf-preserve-v2")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "torchvision", "tonic", "h5py", "numpy", "scipy", "tqdm")
    .add_local_dir(
        ".",
        remote_path="/root/rf_preserve",
        ignore=[".venv", "data", "paper", ".pytest_cache", "__pycache__", "*.pyc"],
    )
)

volume = modal.Volume.from_name("rf-preserve-vol", create_if_missing=True)

BATCH1_TASKS = [
    "lif_abs_vmem_shd",
    "lambda_sweep",
    "omega_zero_ablation",
    "detached_reset",
    "brf_tuning",
    "flicker_5seed",
    "hybrid50_psmnist",
    "hybrid50_retention",
]

BATCH2_TASKS = [
    "shd_v2",
    "dvs_gesture",
    "mnist_full_t4",
    "cifar10_t4",
    "nmnist_fix",
    "motion_freq_v2_energy",
]

ALL_TASKS = BATCH1_TASKS + BATCH2_TASKS


def _link_volume_dirs():
    os.makedirs("/vol/data", exist_ok=True)
    os.makedirs("/vol/results", exist_ok=True)
    os.chdir("/root/rf_preserve")
    for sub in ("data", "results"):
        if os.path.islink(sub):
            continue
        if os.path.exists(sub):
            subprocess.run(["cp", "-rn", f"{sub}/.", f"/vol/{sub}/"], check=False)
            subprocess.run(["rm", "-rf", sub], check=True)
        os.symlink(f"/vol/{sub}", sub)


@app.function(image=image, volumes={"/vol": volume}, timeout=7200)
def precache_all():
    _link_volume_dirs()
    import sys

    sys.path.insert(0, "/root/rf_preserve")
    from src.data import (
        load_shd_data,
        load_dvs_gesture_data,
        load_mnist_full_t4,
        load_cifar10_t4,
        load_nmnist_full,
    )

    print("[1/5] Verifying SHD...", flush=True)
    _, _, _, shd_meta = load_shd_data(val_speakers=(10, 11))
    print(f"  SHD OK: {shd_meta}", flush=True)

    print("[2/5] Verifying/caching DVS128-Gesture...", flush=True)
    _, _, (x_te, _), dvs_meta = load_dvs_gesture_data(timesteps=16, size=64, synthetic_for_test=False)
    pos = x_te[x_te > 0]
    active_mean = float(pos.mean().item()) if pos.numel() > 0 else 0.0
    print(f"  DVS128-Gesture OK: {dvs_meta} | active_mean={active_mean:.3f}", flush=True)
    volume.commit()

    print("[3/5] Verifying/caching MNIST...", flush=True)
    tr_m, val_m, te_m = load_mnist_full_t4()
    print(f"  MNIST OK: {len(tr_m)}/{len(val_m)}/{len(te_m)}", flush=True)
    volume.commit()

    print("[4/5] Verifying/caching CIFAR-10...", flush=True)
    tr_c, val_c, te_c = load_cifar10_t4()
    print(f"  CIFAR-10 OK: {len(tr_c)}/{len(val_c)}/{len(te_c)}", flush=True)
    volume.commit()

    print("[5/5] Verifying/caching N-MNIST (54k/6k/10k)...", flush=True)
    tr_n, val_n, te_n = load_nmnist_full()
    print(f"  N-MNIST OK: {len(tr_n)}/{len(val_n)}/{len(te_n)}", flush=True)
    volume.commit()

    return {
        "shd": shd_meta,
        "dvs": dvs_meta,
        "mnist": [len(tr_m), len(val_m), len(te_m)],
        "cifar10": [len(tr_c), len(val_c), len(te_c)],
        "nmnist": [len(tr_n), len(val_n), len(te_n)],
    }


def _get_sys_mem_gb() -> tuple[float, float]:
    """Return (total_gb, avail_gb) from /proc/meminfo."""
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                info[parts[0].rstrip(":")] = int(parts[1]) / (1024.0 * 1024.0)
    return info.get("MemTotal", 0.0), info.get("MemAvailable", 0.0)


@app.function(image=image, gpu="L4", volumes={"/vol": volume}, timeout=18000, scaledown_window=2)
def run_task(task: str, sanity: bool = False, seeds: str = "", shard_tag: str = "", skip_norec: bool = False, cwru_variant: str = ""):
    _link_volume_dirs()
    os.environ["RF_MODAL_COMMIT"] = "1"
    import torch

    tot_ram, avail_ram = _get_sys_mem_gb()
    n_cpu = os.cpu_count() or 0
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    print(
        f"[Modal T4:{task}] Hardware: GPU={gpu_name} ({vram_gb:.2f} GiB VRAM) | "
        f"CPUs={n_cpu} | RAM={avail_ram:.2f}/{tot_ram:.2f} GiB avail",
        flush=True,
    )

    cmd = ["python", "-u", "scripts/colab_gpu_suite_v2.py", "--tasks", task]
    if sanity:
        cmd.append("--sanity")
    if seeds:
        cmd.extend(["--seeds", seeds])
    if shard_tag:
        cmd.extend(["--shard-tag", shard_tag])
    if skip_norec:
        cmd.append("--skip-norec")
    if cwru_variant:
        cmd.extend(["--cwru-variant", cwru_variant])
    print(f"[Modal T4:{task}] Running: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    dt = time.time() - t0
    est_cost = (dt / 3600.0) * 0.80  # L4 ~$0.80/hr
    print(f"[Modal L4:{task}] Done in {dt/60.0:.2f} min (est L4 cost ~${est_cost:.3f})", flush=True)
    volume.commit()
    return {"task": task, "sanity": sanity, "status": "done", "time_s": round(dt, 1), "est_usd": round(est_cost, 4)}


@app.local_entrypoint()
def main(stage: str = "sanity", tasks: str = "", seeds: str = "", shard_tag: str = ""):
    if tasks:
        task_list = [t.strip() for t in tasks.split(",") if t.strip()]
        print(f"Dispatching custom tasks on T4: {task_list} seeds={seeds or 'default'}")
        results = list(run_task.starmap([(t, False, seeds, shard_tag) for t in task_list]))
    elif stage == "precache":
        print("Pre-caching ALL datasets on CPU worker into rf-preserve-vol...")
        res = precache_all.remote()
        print("All datasets cached & committed:", res)
        return
    elif stage == "sanity":
        print("Running --sanity across ALL tasks on T4...")
        results = [run_task.remote("ALL", True)]
    elif stage == "batch1":
        print(f"Dispatching Batch 1 ({len(BATCH1_TASKS)} tasks) in parallel on T4...")
        results = list(run_task.starmap([(t, False) for t in BATCH1_TASKS]))
    elif stage == "batch2":
        print(f"Dispatching Batch 2 ({len(BATCH2_TASKS)} tasks) in parallel on T4...")
        results = list(run_task.starmap([(t, False) for t in BATCH2_TASKS]))
    elif stage == "batch2_s42":
        sharded = [("shd_v2", False, "42", "s42"), ("dvs_gesture", False, "42", "s42"), ("cifar10_t4", False, "42", "s42"), ("nmnist_fix", False, "42", "s42"), ("mnist_full_t4", False, "", "")]
        print(f"Dispatching Batch 2 seed=42 shards + mnist_full_t4 ({len(sharded)} containers) on T4...")
        results = list(run_task.starmap(sharded))
    elif stage == "s43_s44":
        sharded = [
            ("dvs_gesture", False, "43", "s43", False),
            ("dvs_gesture", False, "44", "s44", False),
            ("cifar10_t4", False, "43", "s43", False),
            ("cifar10_t4", False, "44", "s44", False),
            ("nmnist_fix", False, "43", "s43", False),
            ("nmnist_fix", False, "44", "s44", False),
            ("shd_v2", False, "43", "s43", True),
            ("shd_v2", False, "44", "s44", True),
            ("shd_v2_terminal_check", False, "43", "s43", False),
            ("shd_v2_terminal_check", False, "44", "s44", False),
        ]
        print(f"Dispatching s=43 & s=44 ({len(sharded)} containers) in parallel on L4...")
        results = list(run_task.starmap(sharded))
    elif stage == "cwru":
        variants = [
            "lif_mean",
            "lif_vmem",
            "lif_abs_vmem",
            "twostate_mean",
            "brf_mean",
            "rf_1d_flatten",
            "prf_iq",
            "prf_iq_ab",
            "hybrid_50_signed_noreset_iq_ab",
            "hybrid_50_signed_prf_iq_ab",
        ]
        sharded = [("cwru", False, "", v, False, v) for v in variants]
        print(f"Dispatching all {len(variants)} CWRU variants in parallel on L4...", flush=True)
        results = list(run_task.starmap(sharded))
    elif stage == "full":
        print(f"Dispatching ALL {len(ALL_TASKS)} tasks in parallel on T4...")
        results = list(run_task.starmap([(t, False) for t in ALL_TASKS]))
    else:
        raise ValueError(f"Unknown stage '{stage}'. Use 'sanity', 'batch1', 'batch2', 'batch2_s42', 'full', or --tasks ...")

    print("Completed:", results)
