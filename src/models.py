"""
Spiking network architectures for 1D temporal sequences (SHD / PS-MNIST) and 2D+T vision.
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.neurons import LIFNode, TwoStateLIFNode, SpatioTemporalRFNode, BRFNode, HybridRFNode, PRFNode


def create_neuron(
    neuron_type: str,
    channels: int,
    v_th: float = 1.0,
    alpha_sg: float = 4.0,
    scale_input: bool = False,
    omega_init_range: Tuple[float, float] = (-2.5, 2.5),
    init_gamma: float = 0.2,
    damping_lambda: float = 0.5,
    detach_reset: bool = False,
    brf_kwargs: Optional[Dict] = None,
) -> nn.Module:
    key = neuron_type.lower().strip()
    if key in ("lif", "maxformer"):
        return LIFNode(channels=channels, v_th=v_th, alpha_sg=alpha_sg, scale_input=scale_input)
    if key.startswith("maxpool_"):
        return create_neuron(
            key[len("maxpool_"):],
            channels=channels,
            v_th=v_th,
            alpha_sg=alpha_sg,
            scale_input=scale_input,
            omega_init_range=omega_init_range,
            init_gamma=init_gamma,
            damping_lambda=damping_lambda,
            detach_reset=detach_reset,
            brf_kwargs=brf_kwargs,
        )
    if key == "twostate":
        return TwoStateLIFNode(channels=channels, v_th=v_th, alpha_sg=alpha_sg, scale_input=scale_input)
    if key == "brf":
        return BRFNode(channels=channels, v_th=v_th, alpha_sg=alpha_sg, **(brf_kwargs or {}))
    if key == "prf":
        return PRFNode(channels=channels, v_th=v_th, alpha_sg=alpha_sg, omega_init_range=omega_init_range)
    if key.startswith("hybrid_"):
        parts = key.split("_")
        p_rf = float(parts[1]) / 100.0
        rf_type = "prf" if len(parts) > 2 and parts[2] == "prf" else "coupled"
        return HybridRFNode(
            channels=channels,
            p_rf=p_rf,
            v_th=v_th,
            alpha_sg=alpha_sg,
            damping_lambda=damping_lambda,
            detach_reset=detach_reset,
            rf_type=rf_type,
        )
    if key in ("rf", "rf_2d"):
        return SpatioTemporalRFNode(
            channels=channels,
            v_th=v_th,
            alpha_sg=alpha_sg,
            spatial_mode="2d",
            damping_lambda=damping_lambda,
            omega_init_range=omega_init_range,
            init_gamma=init_gamma,
            detach_reset=detach_reset,
        )
    if key == "rf_1d":
        return SpatioTemporalRFNode(
            channels=channels,
            v_th=v_th,
            alpha_sg=alpha_sg,
            spatial_mode="1d",
            damping_lambda=damping_lambda,
            omega_init_range=omega_init_range,
            init_gamma=init_gamma,
            detach_reset=detach_reset,
        )
    if key == "rf_nospatial":
        return SpatioTemporalRFNode(
            channels=channels,
            v_th=v_th,
            alpha_sg=alpha_sg,
            spatial_mode="none",
            damping_lambda=damping_lambda,
            omega_init_range=omega_init_range,
            init_gamma=init_gamma,
            detach_reset=detach_reset,
        )
    if key == "rf_w0_frozen":
        return SpatioTemporalRFNode(
            channels=channels,
            v_th=v_th,
            alpha_sg=alpha_sg,
            spatial_mode="none",
            damping_lambda=damping_lambda,
            omega_init_range=omega_init_range,
            init_gamma=init_gamma,
            detach_reset=detach_reset,
            omega_zero_frac=0.5,
            freeze_zero_omega=True,
        )
    if key == "rf_w0_learn":
        return SpatioTemporalRFNode(
            channels=channels,
            v_th=v_th,
            alpha_sg=alpha_sg,
            spatial_mode="none",
            damping_lambda=damping_lambda,
            omega_init_range=omega_init_range,
            init_gamma=init_gamma,
            detach_reset=detach_reset,
            omega_zero_frac=0.5,
            freeze_zero_omega=False,
        )
    raise ValueError(f"Unknown neuron_type: {neuron_type}")


class SpikingMLPBlock(nn.Module):
    """Residual 1D spiking block for [T, B, C] sequences."""

    def __init__(
        self,
        dim: int,
        neuron_type: str,
        dropout: float = 0.1,
        scale_input: bool = False,
        damping_lambda: float = 0.5,
        detach_reset: bool = False,
    ):
        super().__init__()
        self.fc = nn.Linear(dim, dim, bias=False)
        self.bn = nn.BatchNorm1d(dim)
        self.drop = nn.Dropout(dropout)
        self.node = create_neuron(
            neuron_type, dim, scale_input=scale_input, damping_lambda=damping_lambda, detach_reset=detach_reset
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        T, B, C = x_seq.shape
        out = self.bn(self.fc(self.drop(x_seq).reshape(T * B, C))).reshape(T, B, C)
        return self.node(out + x_seq)


class SpikingSHDNet(nn.Module):
    """
    Residual 1D spiking network supporting readout_mode:
      - 'flatten': [B, num_chunks * hidden_dim] (boxcar chunks or full T)
      - 'mean': O(1) temporal average [B, hidden_dim]
      - 'max': O(1) temporal max pool [B, hidden_dim]
      - 'iq_envelope': O(1) streaming quadrature envelope mean [B, hidden_dim]
    """

    def __init__(
        self,
        in_channels: int = 140,
        hidden_dim: int = 128,
        num_classes: int = 20,
        depth: int = 3,
        num_chunks: int = 5,
        neuron_type: str = "rf_1d",
        dropout: float = 0.1,
        scale_input: bool = False,
        readout_mode: str = "flatten",
        damping_lambda: float = 0.5,
        detach_reset: bool = False,
        recurrent: bool = False,
        use_readout_bn: bool = True,
        signed_dc: bool = False,
        terminal_no_reset: bool = False,
    ):
        super().__init__()
        self.num_chunks = num_chunks
        self.readout_mode = readout_mode.lower().strip()
        self.recurrent = recurrent
        self.use_readout_bn = use_readout_bn
        self.stem_fc = nn.Linear(in_channels, hidden_dim, bias=False)
        self.stem_bn = nn.BatchNorm1d(hidden_dim)
        self.stem_node = create_neuron(
            neuron_type, hidden_dim, scale_input=scale_input, damping_lambda=damping_lambda, detach_reset=detach_reset
        )
        self.rec_fc = nn.Linear(hidden_dim, hidden_dim, bias=False) if recurrent else None
        if self.rec_fc is not None:
            nn.init.orthogonal_(self.rec_fc.weight, gain=0.2)
        self.blocks = nn.ModuleList(
            [
                SpikingMLPBlock(
                    hidden_dim,
                    neuron_type,
                    dropout=dropout,
                    scale_input=scale_input,
                    damping_lambda=damping_lambda,
                    detach_reset=detach_reset,
                )
                for _ in range(depth - 1)
            ]
        )
        if len(self.blocks) > 0:
            term_node = self.blocks[-1].node
            if hasattr(term_node, "signed_dc"):
                term_node.signed_dc = bool(signed_dc)
            if hasattr(term_node, "terminal_no_reset"):
                term_node.terminal_no_reset = bool(terminal_no_reset)
        out_dim = hidden_dim * num_chunks if self.readout_mode == "flatten" else hidden_dim
        self.readout_bn = nn.BatchNorm1d(out_dim) if use_readout_bn else None
        self.classifier = nn.Linear(out_dim, num_classes)

    def forward_with_intermediates(
        self, x_seq: torch.Tensor, tap_layers: Tuple[int, ...] = (1, 3)
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        T, B, C_in = x_seq.shape
        taps: Dict[int, torch.Tensor] = {}

        h = self.stem_bn(self.stem_fc(x_seq.reshape(T * B, C_in))).reshape(T, B, -1)
        h = self.stem_node(h, rec_weight=self.rec_fc.weight) if self.rec_fc is not None else self.stem_node(h)
        if 1 in tap_layers:
            taps[1] = h

        iq_env = None
        for idx, block in enumerate(self.blocks, start=2):
            if idx == len(self.blocks) + 1 and hasattr(block.node, "_aux_mode"):
                if self.readout_mode in ("iq_envelope", "iq_alphabeta", "iq_l1"):
                    env_mode = "alphabeta" if self.readout_mode == "iq_alphabeta" else ("l1" if self.readout_mode == "iq_l1" else "l2")
                    block.node._aux_mode = env_mode
                    h = block(h)
                    iq_env = block.node._last_aux
                    block.node._aux_mode = None
                    block.node._last_aux = None
                elif self.readout_mode in ("vmem_mean", "vmem_abs_mean"):
                    block.node._aux_mode = self.readout_mode
                    h = block(h)
                    iq_env = block.node._last_aux
                    block.node._aux_mode = None
                    block.node._last_aux = None
                else:
                    h = block(h)
            else:
                h = block(h)
            if idx in tap_layers:
                taps[idx] = h

        if self.readout_mode in ("iq_envelope", "iq_alphabeta", "iq_l1", "vmem_mean", "vmem_abs_mean"):
            feat = (iq_env if iq_env is not None else h).mean(dim=0)
        elif self.readout_mode == "mean":
            feat = h.mean(dim=0)
        elif self.readout_mode == "max":
            feat = h.max(dim=0).values
        else:
            chunk_size = T // self.num_chunks
            h_chunks = h[: chunk_size * self.num_chunks].reshape(self.num_chunks, chunk_size, B, -1).mean(dim=1)
            feat = h_chunks.permute(1, 0, 2).reshape(B, -1)
        if self.readout_bn is not None and (feat.shape[0] > 1 or not self.training):
            feat = self.readout_bn(feat)
        return self.classifier(feat), taps

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_intermediates(x_seq, tap_layers=())
        return logits


class SpikingResBlock2D(nn.Module):
    """Residual 2D spiking conv block for [T, B, C, H, W] sequences."""

    def __init__(
        self,
        channels: int,
        neuron_type: str,
        use_maxpool_boost: bool = False,
        scale_input: bool = False,
        omega_init_range: Tuple[float, float] = (-2.5, 2.5),
        init_gamma: float = 0.2,
        damping_lambda: float = 0.5,
        detach_reset: bool = False,
        brf_kwargs: Optional[Dict] = None,
        skip_mode: str = "aligned",
    ):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.use_maxpool_boost = use_maxpool_boost
        self.skip_mode = skip_mode.lower().strip()
        self.node = create_neuron(
            neuron_type,
            channels,
            scale_input=scale_input,
            omega_init_range=omega_init_range,
            init_gamma=init_gamma,
            damping_lambda=damping_lambda,
            detach_reset=detach_reset,
            brf_kwargs=brf_kwargs,
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        T, B, C, H, W = x_seq.shape
        out = self.bn(self.conv(x_seq.reshape(T * B, C, H, W)))
        if self.use_maxpool_boost:
            out = out + F.max_pool2d(out, kernel_size=3, stride=1, padding=1)
        skip = x_seq
        if self.skip_mode == "swapped" and hasattr(self.node, "n_dc") and self.node.n_dc > 0:
            skip = torch.roll(x_seq, shifts=self.node.n_dc, dims=2)
        return self.node(out.reshape(T, B, C, H, W) + skip)


class DeepSpikingResNet(nn.Module):
    """
    2D Deep Spiking ResNet with native support for:
      - 'lif', 'twostate', 'maxpool_lif' (alias 'maxformer'), 'rf', 'rf_nospatial', 'rf_2stage'
    Aligned 2-stage placement (stem + mid-block (depth-1)//2) for both maxpool_lif and rf_2stage.
    """

    def __init__(
        self,
        in_channels: int = 2,
        channels: int = 16,
        num_classes: int = 10,
        depth: int = 12,
        timesteps: int = 16,
        neuron_type: str = "rf",
        pool_size: int = 1,
        scale_input: bool = False,
        omega_init_range: Tuple[float, float] = (-2.5, 2.5),
        init_gamma: float = 0.2,
        damping_lambda: float = 0.5,
        detach_reset: bool = False,
        brf_kwargs: Optional[Dict] = None,
        readout_mode: str = "flatten",
        skip_mode: str = "aligned",
        downsample: bool = False,
        use_readout_bn: bool = True,
    ):
        super().__init__()
        self.pool_size = pool_size
        self.readout_mode = readout_mode.lower().strip()
        self.downsample = downsample
        self.ds_blocks = {max(2, depth // 3), max(3, (2 * depth) // 3)} if (downsample and depth >= 4) else set()
        n_key = neuron_type.lower().strip()
        is_maxpool = n_key == "maxformer" or n_key.startswith("maxpool_")
        is_rf_2stage = n_key == "rf_2stage"
        is_hyb_stage = n_key == "hybrid_stage"
        mid_idx = (depth - 1) // 2
        stage1_end = max(1, depth // 3)

        self.stem_conv = nn.Conv2d(in_channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(channels)
        self.stem_use_maxpool = is_maxpool
        stem_type = "rf" if is_rf_2stage else ("hybrid_25" if is_hyb_stage else n_key)
        self.stem_node = create_neuron(
            stem_type,
            channels,
            scale_input=scale_input,
            omega_init_range=omega_init_range,
            init_gamma=init_gamma,
            damping_lambda=damping_lambda,
            detach_reset=detach_reset,
            brf_kwargs=brf_kwargs,
        )

        self.blocks = nn.ModuleList(
            [
                SpikingResBlock2D(
                    channels=channels,
                    neuron_type=(
                        "rf"
                        if (is_rf_2stage and i == mid_idx)
                        else ("rf_nospatial" if is_rf_2stage else (("hybrid_25" if i + 2 <= stage1_end else "hybrid_50") if is_hyb_stage else n_key))
                    ),
                    use_maxpool_boost=(is_maxpool and i == mid_idx),
                    scale_input=scale_input,
                    omega_init_range=omega_init_range,
                    init_gamma=init_gamma,
                    damping_lambda=damping_lambda,
                    detach_reset=detach_reset,
                    brf_kwargs=brf_kwargs,
                    skip_mode=skip_mode,
                )
                for i in range(depth - 1)
            ]
        )
        out_dim = channels * timesteps * pool_size * pool_size if self.readout_mode == "flatten" else channels * pool_size * pool_size
        self.readout_bn = nn.BatchNorm1d(out_dim) if use_readout_bn else None
        self.classifier = nn.Linear(out_dim, num_classes)

    def forward_with_intermediates(
        self, x_seq: torch.Tensor, tap_layers: Tuple[int, ...] = (1, 6, 12)
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        T, B, C_in, H, W = x_seq.shape
        taps: Dict[int, torch.Tensor] = {}

        stem_out = self.stem_bn(self.stem_conv(x_seq.reshape(T * B, C_in, H, W)))
        if self.stem_use_maxpool:
            stem_out = stem_out + F.max_pool2d(stem_out, kernel_size=3, stride=1, padding=1)
        h = self.stem_node(stem_out.reshape(T, B, -1, H, W))
        if 1 in tap_layers:
            taps[1] = h

        aux = None
        for idx, block in enumerate(self.blocks, start=2):
            if idx == len(self.blocks) + 1 and self.readout_mode != "flatten" and hasattr(block.node, "_aux_mode"):
                if self.readout_mode in ("iq_envelope", "iq_alphabeta", "iq_l1"):
                    env_mode = "alphabeta" if self.readout_mode == "iq_alphabeta" else ("l1" if self.readout_mode == "iq_l1" else "l2")
                    block.node._aux_mode = env_mode
                    h = block(h)
                    aux = block.node._last_aux
                    block.node._aux_mode = None
                    block.node._last_aux = None
                elif self.readout_mode in ("vmem_mean", "vmem_abs_mean"):
                    block.node._aux_mode = self.readout_mode
                    h = block(h)
                    aux = block.node._last_aux
                    block.node._aux_mode = None
                    block.node._last_aux = None
                else:
                    h = block(h)
            else:
                h = block(h)
            if idx in self.ds_blocks and h.shape[3] >= 4 and h.shape[4] >= 4:
                C_cur, H_cur, W_cur = h.shape[2], h.shape[3], h.shape[4]
                h = F.avg_pool2d(h.reshape(T * B, C_cur, H_cur, W_cur), kernel_size=2, stride=2).reshape(
                    T, B, C_cur, H_cur // 2, W_cur // 2
                )
            if idx in tap_layers:
                taps[idx] = h

        readout_src = aux if (aux is not None and self.readout_mode != "flatten") else h
        if self.pool_size == 1:
            feat_t = readout_src.mean(dim=(3, 4))
        else:
            C, H_cur, W_cur = readout_src.shape[2], readout_src.shape[3], readout_src.shape[4]
            feat_t = F.adaptive_avg_pool2d(readout_src.reshape(T * B, C, H_cur, W_cur), (self.pool_size, self.pool_size)).reshape(
                T, B, C * self.pool_size * self.pool_size
            )
        if self.readout_mode == "flatten":
            feat = feat_t.permute(1, 0, 2).reshape(B, -1)
        else:
            feat = feat_t.mean(dim=0)
        if self.readout_bn is not None and (feat.shape[0] > 1 or not self.training):
            feat = self.readout_bn(feat)
        return self.classifier(feat), taps

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_intermediates(x_seq, tap_layers=())
        return logits
