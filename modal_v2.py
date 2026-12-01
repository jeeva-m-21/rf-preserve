"""Modal L4 detached parallel sharded runner for RF-Preserve v2 (Phases 1-3)."""

import os
import subprocess
import modal

app = modal.App("rf-preserve-v2")
vol = modal.Volume.from_name("rf-preserve-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "torchvision", "numpy", "scipy", "h5py")
    .add_local_file("rf_preserve.py", "/workspace/rf_preserve.py")
    .add_local_file("run_v2.py", "/workspace/run_v2.py")
    .add_local_file("exp6d_eval.py", "/workspace/exp6d_eval.py")
    .add_local_file("archive_v1_results/v2_cifar10_t4.json", "/workspace/archive_v1_results/v2_cifar10_t4.json")
)


def _setup_workspace():
    os.chdir("/workspace")
    if not os.path.exists("data"):
        os.symlink("/vol/data", "data")
    os.makedirs("/vol/results/runs", exist_ok=True)
    os.makedirs("/vol/results/checkpoints", exist_ok=True)
    if not os.path.exists("results"):
        os.symlink("/vol/results", "results")


@app.function(image=image, cpu=2, volumes={"/vol": vol}, timeout=1800, scaledown_window=2)
def precache_and_list(phase: str = "all"):
    _setup_workspace()
    import sys
    sys.path.insert(0, "/workspace")
    import rf_preserve as rp
    import run_v2

    rp.load_cwru_data(timesteps=128)
    rp.load_cwru_cross_load_data(timesteps=128, train_loads=(0, 1, 2), test_loads=(3,))
    rp.load_shd_data(speaker_disjoint=True)
    rp.load_psmnist_data()
    rp.load_dvs_gesture_data(timesteps=16, size=64)
    rp.load_nmnist_full(timesteps=16)
    vol.commit()
    return run_v2.get_phase_jobs(phase)


@app.function(image=image, gpu="L4", volumes={"/vol": vol}, timeout=7200, scaledown_window=2)
def run_job_remote(exp: str, variant: str, seed: int, overwrite: bool = False):
    _setup_workspace()
    vol.reload()
    out_file = f"/vol/results/runs/{exp}__{variant}__s{seed}.json"
    if (not overwrite) and os.path.exists(out_file):
        print(f"[SKIP] {exp}/{variant} s={seed} already on Volume.", flush=True)
        return out_file

    cmd = ["python", "-u", "run_v2.py", "--exp", exp, "--variant", variant, "--seed", str(seed)]
    if overwrite:
        cmd.append("--overwrite")
    subprocess.run(cmd, check=True)
    vol.commit()
    return out_file


@app.function(image=image, cpu=2, volumes={"/vol": vol}, timeout=86400, scaledown_window=2)
def orchestrate_remote(phase: str = "all", overwrite: bool = False, max_jobs: int = 0):
    """Runs entirely in Modal cloud so --detach survives local machine shutdown."""
    _setup_workspace()
    jobs = precache_and_list.remote(phase=phase)
    if max_jobs > 0:
        jobs = jobs[:max_jobs]
    print(f"[ORCHESTRATOR] Fanning out {len(jobs)} sharded L4 jobs for phase={phase}...", flush=True)
    args_list = [(exp, var, seed, overwrite) for (exp, var, seed) in jobs]
    done = 0
    for out_file in run_job_remote.starmap(args_list, return_exceptions=True):
        done += 1
        print(f"[ORCHESTRATOR] {done}/{len(jobs)} complete -> {out_file}", flush=True)
        with open("/vol/results/progress.log", "a") as lf:
            lf.write(f"{done}/{len(jobs)} {out_file}\n")
    vol.reload()
    subprocess.run(["python", "-u", "run_v2.py", "--aggregate", "--phase", phase], check=True)
    vol.commit()
    print(f"[ORCHESTRATOR] Phase {phase} complete and aggregated on rf-preserve-vol!", flush=True)


@app.function(image=image, gpu="L4", volumes={"/vol": vol}, timeout=1800, scaledown_window=2)
def run_exp6d_remote():
    _setup_workspace()
    vol.reload()
    subprocess.run(["python", "-u", "exp6d_eval.py"], check=True)
    vol.commit()
    return "/vol/results/exp6d_diagnostics.json"


@app.local_entrypoint()
def main(phase: str = "phase1", overwrite: bool = False, max_jobs: int = 0):
    if phase == "exp6d":
        out_path = run_exp6d_remote.remote()
        print(f"Exp 6D complete -> {out_path}", flush=True)
        return
    fc = orchestrate_remote.spawn(phase=phase, overwrite=overwrite, max_jobs=max_jobs)
    print(f"Spawned detached orchestrator FunctionCall: {fc.object_id}", flush=True)
