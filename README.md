# RF-Preserve

Official reproduction code for **RF-Preserve: Hybrid DC-Anchored Resonator Filterbanks and $O(1)$ Quadrature Readout for Deep Spiking Neural Networks**.

## Repository Contents

- `src/` — Neuron models (`LIFNode`, `TwoStateLIFNode`, `SpatioTemporalRFNode`, `HybridRFNode`, `BRFNode`, `PRFNode`), 1D/2D+T backbones (`SpikingSHDNet`, `DeepSpikingResNet`), dataset loaders (`src/data.py`), 45 nm CMOS energy profiler (`src/energy.py`), and spectral diagnostics (`src/spectral.py`).
- `scripts/` — Experiment runner (`colab_gpu_suite_v2.py`), Modal L4 runner (`modal_runner.py`), and figure generator (`generate_figures.py`).
- `tests/` — Unit and integration test suite (`test_suite.py`).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision tonic h5py numpy scipy matplotlib pytest
```

## Verify Installation

```bash
pytest -q tests/test_suite.py
python scripts/colab_gpu_suite_v2.py --sanity --offline-sanity --tasks ALL
```

## Reproduce Experiments

All datasets (CWRU 12 kHz, SHD, DVS128-Gesture, MNIST, CIFAR-10, N-MNIST, PS-MNIST) are automatically downloaded and cached under `data/` by `src/data.py`.

```bash
# Run individual tasks locally / on CUDA GPU
python -u scripts/colab_gpu_suite_v2.py --tasks cwru
python -u scripts/colab_gpu_suite_v2.py --tasks shd_v2 shd_v2_terminal_check
python -u scripts/colab_gpu_suite_v2.py --tasks dvs_gesture
python -u scripts/colab_gpu_suite_v2.py --tasks mnist_full_t4 cifar10_t4 nmnist_fix
python -u scripts/colab_gpu_suite_v2.py --tasks motion_freq_v2_energy hybrid50_psmnist hybrid50_retention

# Or run on Modal L4 GPUs
modal run scripts/modal_runner.py --stage cwru
modal run scripts/modal_runner.py --stage batch1
modal run scripts/modal_runner.py --stage batch2
```
