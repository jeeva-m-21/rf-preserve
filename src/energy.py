"""
45nm CMOS Silicon Energy & Memory Access Profiler.

Bills:
  - Synaptic: First layer & continuous classifier dense MACs (4.6 pJ); hidden event ACs (0.9 pJ)
  - Somatic updates INCLUDING reset & threshold comparison:
      LIF:         1 mult + 1 add (update) + 1 add + 1 cmp (reset) = 1*3.7 + 3*0.9 = 6.4 pJ
      TwoStateLIF: 4 mults + 3 adds (update) + 1 mult + 2 adds + 1 cmp (reset) = 5*3.7 + 6*0.9 = 23.9 pJ
      BRF:         4 mults + 4 adds (update) + 2 adds + 1 cmp (reset) = 4*3.7 + 7*0.9 = 21.1 pJ
      RF:          4 mults + 3 adds (update) + 1 mult + 2 adds + 1 cmp (reset) = 5*3.7 + 6*0.9 = 23.9 pJ
  - Dendritic Laplacian: 2D (2 mults + 9 adds = 15.5 pJ), 1D (2 mults + 3 adds = 10.1 pJ)
  - 45nm SRAM State Read+Write Traffic: 5.0 pJ per 32-bit state word per neuron-step
      (LIF=1 word=5.0 pJ, TwoStateLIF=2 words=10.0 pJ, RF=2 words=10.0 pJ, BRF=3 words=15.0 pJ)
"""

from typing import Dict
import torch
import torch.nn as nn

from src.neurons import LIFNode, TwoStateLIFNode, SpatioTemporalRFNode, BRFNode, HybridRFNode, PRFNode

E_MAC_PJ = 4.6
E_AC_PJ = 0.9
E_MULT_PJ = 3.7
E_ADD_PJ = 0.9
E_CMP_PJ = 0.9
E_SRAM_RW_PJ = 10.0  # 5.0 pJ read + 5.0 pJ write per 32-bit state word per timestep

SOMATIC_PJ = {
    LIFNode: 1 * E_MULT_PJ + 2 * E_ADD_PJ + E_CMP_PJ,               # 6.4 pJ
    TwoStateLIFNode: 5 * E_MULT_PJ + 5 * E_ADD_PJ + E_CMP_PJ,       # 23.9 pJ
    BRFNode: 6 * E_MULT_PJ + 7 * E_ADD_PJ + E_CMP_PJ,               # 29.4 pJ (true Higuchi BRF)
    SpatioTemporalRFNode: 5 * E_MULT_PJ + 5 * E_ADD_PJ + E_CMP_PJ,  # 23.9 pJ
    PRFNode: 5 * E_MULT_PJ + 5 * E_ADD_PJ + E_CMP_PJ,               # 23.9 pJ
}

STATE_WORDS = {
    LIFNode: 1,
    TwoStateLIFNode: 2,
    SpatioTemporalRFNode: 2,
    BRFNode: 3,
    PRFNode: 3,
}


def _layer_macs(layer: nn.Module, inp_shape: tuple) -> int:
    if isinstance(layer, nn.Conv2d):
        c_in, h_in, w_in = inp_shape[-3:]
        kh, kw = layer.kernel_size if isinstance(layer.kernel_size, tuple) else (layer.kernel_size, layer.kernel_size)
        ph, pw = layer.padding if isinstance(layer.padding, tuple) else (layer.padding, layer.padding)
        sh, sw = layer.stride if isinstance(layer.stride, tuple) else (layer.stride, layer.stride)
        h_out = (h_in + 2 * ph - kh) // sh + 1
        w_out = (w_in + 2 * pw - kw) // sw + 1
        return int(kh * kw * (c_in // layer.groups) * layer.out_channels * h_out * w_out)
    if isinstance(layer, nn.Linear):
        return int(layer.in_features * layer.out_features)
    return 0


class EnergyMeter:
    """Profiles synaptic, somatic (incl. reset), dendritic, and SRAM state-traffic 45nm energy."""

    def __init__(self, model: nn.Module):
        self.model = model
        self._hooks = []
        self.syn_macs = []
        self.neuron_stats = []
        self._register()

    def _register(self):
        for name, mod in self.model.named_modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                def syn_hook(m, inp, out, n=name):
                    self.syn_macs.append((n, _layer_macs(m, inp[0].shape), inp[0].detach()))
                self._hooks.append(mod.register_forward_hook(syn_hook))
            elif isinstance(mod, (LIFNode, TwoStateLIFNode, BRFNode, SpatioTemporalRFNode, PRFNode)):
                # Skip child nodes inside HybridRFNode so we don't double-count
                if any(isinstance(p, HybridRFNode) for p in self.model.modules() if mod in p.children()):
                    continue
                def neu_hook(m, inp, out, n=name):
                    s = out.detach()
                    self.neuron_stats.append((n, type(m), getattr(m, "spatial_mode", "none"), s.shape, float(s.mean().item())))
                self._hooks.append(mod.register_forward_hook(neu_hook))
            elif isinstance(mod, HybridRFNode):
                def hyb_hook(m, inp, out, n=name):
                    s = out.detach()
                    if m.n_dc > 0:
                        s_dc = s[:, :, : m.n_dc]
                        self.neuron_stats.append((n + ".dc", LIFNode, "none", s_dc.shape, float(s_dc.mean().item())))
                    if m.n_rf > 0:
                        s_rf = s[:, :, m.n_dc :]
                        self.neuron_stats.append((n + ".rf", type(m.rf_node), "none", s_rf.shape, float(s_rf.mean().item())))
                self._hooks.append(mod.register_forward_hook(hyb_hook))

    def reset(self):
        self.syn_macs.clear()
        self.neuron_stats.clear()

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    @torch.no_grad()
    def measure(self, x_seq: torch.Tensor) -> Dict[str, float]:
        self.reset()
        self.model.eval()
        _ = self.model(x_seq)

        T = x_seq.shape[0]
        syn_pj, ann_pj, total_sops, total_dense_macs = 0.0, 0.0, 0.0, 0.0

        for idx, (name, macs_per_step, inp_tensor) in enumerate(self.syn_macs):
            is_classifier = "classifier" in name
            steps = 1 if is_classifier else T
            ann_pj += macs_per_step * steps * E_MAC_PJ
            if idx == 0 or is_classifier:
                dense = macs_per_step * steps
                total_dense_macs += dense
                syn_pj += dense * E_MAC_PJ
            else:
                fr = float((inp_tensor > 0).float().mean().item())
                sops = macs_per_step * steps * fr
                total_sops += sops
                syn_pj += sops * E_AC_PJ

        rec_fc = getattr(self.model, "rec_fc", None)
        if rec_fc is not None and self.neuron_stats:
            rec_macs = int(rec_fc.in_features * rec_fc.out_features)
            stem_fr = self.neuron_stats[0][4]
            ann_pj += rec_macs * T * E_MAC_PJ
            sops_rec = rec_macs * T * stem_fr
            total_sops += sops_rec
            syn_pj += sops_rec * E_AC_PJ

        soma_pj, dend_pj, sram_pj = 0.0, 0.0, 0.0
        frs = []
        for _, n_cls, s_mode, s_shape, fr in self.neuron_stats:
            frs.append(fr)
            n_neurons = 1
            for d in s_shape[2:]:
                n_neurons *= d
            n_steps = s_shape[0] * n_neurons
            soma_pj += n_steps * SOMATIC_PJ[n_cls]
            sram_pj += n_steps * STATE_WORDS[n_cls] * E_SRAM_RW_PJ
            if s_mode == "2d":
                dend_pj += n_steps * (2 * E_MULT_PJ + 9 * E_ADD_PJ)
            elif s_mode == "1d":
                dend_pj += n_steps * (2 * E_MULT_PJ + 3 * E_ADD_PJ)

        readout_pj = 0.0
        ro_mode = getattr(self.model, "readout_mode", "flatten")
        if ro_mode in ("iq_envelope", "iq_alphabeta", "iq_l1", "vmem_abs_mean") and self.neuron_stats:
            # Terminal layer elements (last block; may have .dc + .rf entries for HybridRFNode)
            last_prefix = self.neuron_stats[-1][0].rsplit(".", 1)[0] if "." in self.neuron_stats[-1][0] else self.neuron_stats[-1][0]
            for n_name, n_cls, _, s_shape, _ in self.neuron_stats:
                n_prefix = n_name.rsplit(".", 1)[0] if "." in n_name else n_name
                if n_prefix != last_prefix:
                    continue
                n_steps = s_shape[0]
                for d in s_shape[2:]:
                    n_steps *= d
                if n_cls is LIFNode or ro_mode in ("iq_l1", "vmem_abs_mean"):
                    readout_pj += n_steps * E_ADD_PJ
                elif ro_mode == "iq_alphabeta":
                    readout_pj += n_steps * (2 * E_ADD_PJ + E_CMP_PJ)  # 2.7 pJ
                else:
                    readout_pj += n_steps * (2 * E_MULT_PJ + E_ADD_PJ + 4.0)  # 8.3 pJ + ~4.0 pJ Sqrt

        compute_pj = syn_pj + soma_pj + dend_pj + readout_pj
        total_pj = compute_pj + sram_pj
        weight_fetches = total_dense_macs + total_sops
        weight_sram_32_pj = weight_fetches * 5.0   # 5.0 pJ per 32-bit weight read
        weight_sram_16_pj = weight_fetches * 2.5   # 2.5 pJ per 16-bit INT16 weight read
        return {
            "compute_uj": compute_pj * 1e-6,
            "sram_uj": sram_pj * 1e-6,
            "total_uj": total_pj * 1e-6,
            "weight_sram_32_uj": weight_sram_32_pj * 1e-6,
            "weight_sram_16_uj": weight_sram_16_pj * 1e-6,
            "total_with_weight_sram_uj": (total_pj + weight_sram_32_pj) * 1e-6,
            "total_with_weight_sram_16_uj": (total_pj + weight_sram_16_pj) * 1e-6,
            "synaptic_uj": syn_pj * 1e-6,
            "somatic_uj": soma_pj * 1e-6,
            "dendritic_uj": dend_pj * 1e-6,
            "readout_uj": readout_pj * 1e-6,
            "ann_equiv_uj": ann_pj * 1e-6,
            "eer_compute": ann_pj / max(compute_pj, 1e-12),
            "eer_total": ann_pj / max(total_pj, 1e-12),
            "sops_millions": total_sops * 1e-6,
            "mean_fr": float(sum(frs) / max(len(frs), 1)),
        }
