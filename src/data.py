"""
Cached, deterministic dataset loaders for RF-Preserve benchmarks:
  - SHD (speaker-disjoint validation split)
  - DVS128-Gesture (binned to T=16, 64x64, cached .pt)
  - Full Static MNIST (50k/10k/10k)
  - CIFAR-10 (45k/5k/10k)
  - PS-MNIST (50k/10k/10k, T=98, 8 px/step)
  - Full N-MNIST (54k/6k/10k, T=16, 34x34)
"""

import math
import os
from typing import Dict, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import TensorDataset
import torchvision
import torchvision.transforms as T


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
        # Remove 0-byte corrupted tarballs if present from an interrupted download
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

    # User-disjoint validation: hold out last 3 training users (~13% of train)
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
    """Permuted Sequential MNIST (50k/10k/10k, T=98 steps of 8 pixels)."""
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
        # GCS tarball extracts to cifar-10-batches-py (or cifar-10-batches-py inside data_dir)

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


def make_motion_freq_dataset(
    n_per_class: int = 100, T: int = 16, H: int = 16, W: int = 16, seed: int = 42
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """8-class 2D+T moving Gabor/oscillation benchmark (4 temporal frequencies x 2 drift axes)."""
    rng = np.random.RandomState(seed)
    num_classes = 8
    omegas = [0.4, 1.0, 1.8, 2.7]
    total = n_per_class * num_classes
    X = np.zeros((total, T, 2, H, W), dtype=np.float32)
    Y = np.zeros(total, dtype=np.int64)

    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    idx = 0
    for c in range(num_classes):
        omega = omegas[c % 4]
        horiz = (c // 4) == 0
        for _ in range(n_per_class):
            phase = rng.uniform(0, 2 * math.pi)
            pos0 = rng.uniform(3.0, 12.0)
            vel = rng.choice([-0.4, 0.4])
            for t in range(T):
                pos = (pos0 + vel * t) % H
                dist = np.abs(xx - pos) if horiz else np.abs(yy - pos)
                bar = np.exp(-0.5 * (dist / 1.2) ** 2)
                mod = math.sin(omega * t + phase)
                X[idx, t, 0] = np.maximum(bar * mod, 0.0)
                X[idx, t, 1] = np.maximum(-bar * mod, 0.0)
            X[idx] += rng.normal(0.0, 0.15, size=(T, 2, H, W)).astype(np.float32)
            Y[idx] = c
            idx += 1

    perm = rng.permutation(total)
    X, Y = torch.from_numpy(X[perm]), torch.from_numpy(Y[perm])
    n_tr = int(0.6 * total)
    n_val = int(0.2 * total)
    return X[:n_tr], Y[:n_tr], X[n_tr : n_tr + n_val], Y[n_tr : n_tr + n_val], X[n_tr + n_val :], Y[n_tr + n_val :]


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


def load_cwru_data(
    data_dir: str = "data/cwru",
    timesteps: int = 128,
    cache_path: str = "",
) -> Tuple[TensorDataset, TensorDataset, TensorDataset, Dict]:
    """
    10-class CWRU 12 kHz Drive-End bearing fault dataset (0-3 HP loads).
    Contiguous non-overlapping 70/15/15 temporal block split per .mat file,
    all non-overlapping windows of length `timesteps` (in_channels=1),
    with train-only z-score normalization.
    """
    import urllib.request
    import scipy.io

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

    os.makedirs(data_dir, exist_ok=True)
    base_url = "https://engineering.case.edu/sites/default/files/{}.mat"
    tr_x, tr_y, va_x, va_y, te_x, te_y = [], [], [], [], [], []

    for cls_idx, (_, fids) in enumerate(CWRU_FILES.items()):
        for fid in fids:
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
            arr = mat[key].squeeze().astype(np.float32)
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
