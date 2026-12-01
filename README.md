# RF-Preserve: Hybrid DC-Anchored Complex Resonator Filterbanks for Deep Spiking Neural Networks

Core implementation for **RF-Preserve** — Hybrid DC-anchored Resonate-and-Fire (`HybridRFNode`) neurons, $O(1)$ shift-invariant `Signed-DC + αβ-I/Q` quadrature readout, 45 nm CMOS bit-width-consistent (`W32/S32` & `W8/S16`) energy accounting, BN-folded fixed-point quantization (`W16/S16`, `W8/S16`, `W8/S8`), and multi-seed / Modal L4 orchestration.

## Repository Structure

| File | Description |
| :--- | :--- |
| `rf_preserve.py` | Core neuron models (`LIFNode`, `TwoStateLIFNode`, `SpatioTemporalRFNode`, `BRFNode`, `ExactPolarBRFNode`, `PRFNode`, `HybridRFNode`), `TorchScript` recurrence loops, network architectures (`SpikingSHDNet`, `SpikingConv1DNet`, `DeepSpikingResNet`), dataset loaders, BN-folded fixed-point quantization, and 45 nm CMOS `EnergyMeter`. |
| `run_v2.py` | Unified experiment runner supporting single-job execution, `bfloat16` autocast + FP32 recurrence, shift-invariance evaluation, quantization evaluation, and `ddof=1` result aggregation. |
| `modal_v2.py` | Detached parallel Modal L4 GPU orchestrator (`orchestrate_remote`, `run_job_remote`, `run_exp6d_remote`) backed by Modal Volume `rf-preserve-vol`. |
| `exp6d_eval.py` | Zero-training diagnostic evaluation script on saved checkpoints: post-`readout_bn` branch zero-out causal ablation with random-50% control and learned $(\rho, \omega)$ pole spectrum extraction. |

## Setup

```bash
python -m venv .venv
.venv/bin/pip install torch torchvision numpy scipy h5py modal
```

## Usage

### Run a Single Experiment Locally
```bash
.venv/bin/python run_v2.py --exp cwru_cross --variant hybrid_50_prf --seed 42
```

### Run on Modal (Detached Parallel L4 GPUs)
```bash
# Phase 1 (main benchmarks) or Phase 2 (ablations)
.venv/bin/modal run --detach modal_v2.py --phase phase2

# Exp 6D (zero-training checkpoint diagnostics)
.venv/bin/modal run modal_v2.py --phase exp6d
```
