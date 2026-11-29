"""
Generates publication-grade vector PDF figures directly from results/*.json.
"""

import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullFormatter

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

OUT_DIR = os.path.join("paper", "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def _draw_box(ax, x, y, w, h, title, subtitle="", fc="#f4f6f9", ec="#2c3e50", lw=1.1):
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=fc, edgecolor=ec, linewidth=lw
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center",
                fontsize=7.0, fontweight="bold", color="#1a252f")
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                fontsize=5.6, color="#34495e", linespacing=1.2)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=7.0, fontweight="bold", color="#1a252f")


def _arrow(ax, x1, y1, x2, y2, color="#2c3e50", ls="-"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, ls=ls, mutation_scale=8)
    )


def make_fig_arch():
    fig, ax = plt.subplots(figsize=(7.0, 2.35), dpi=300)
    ax.set_xlim(0, 15.6)
    ax.set_ylim(0, 4.85)
    ax.axis("off")

    # 1. Input / Synaptic Block
    _draw_box(
        ax, 0.12, 1.95, 2.35, 1.28,
        "Synaptic Block",
        "Conv/Linear + BN + Skip\n$x[t] \\in \\mathbb{R}^{B\\times C\\times H\\times W}$",
        fc="#eef5fc", ec="#1f77b4"
    )

    # 2. Outer HybridRFNode container
    hyb_bg = FancyBboxPatch(
        (2.80, 0.18), 7.55, 4.42, boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="#fbfcfd", edgecolor="#34495e", linewidth=1.15, linestyle="--"
    )
    ax.add_patch(hyb_bg)
    ax.text(
        6.575, 4.40,
        "Hybrid DC-Anchored Filterbank (HybridRFNode): $C = C_{\\mathrm{DC}} + C_{\\mathrm{RF}}$",
        ha="center", va="center", fontsize=6.9, fontweight="bold", color="#1a252f"
    )

    # Top branch: LIF DC Anchor
    _draw_box(
        ax, 3.00, 2.95, 3.10, 1.08,
        "LIF DC Anchor",
        "$u_{\\mathrm{DC}}[t]=\\beta_c u_{\\mathrm{DC}}^+[t-1]+x_{\\mathrm{DC}}[t]$\n$(1-p_{\\mathrm{RF}})C$, 1 SRAM word",
        fc="#f4f6f7", ec="#555555"
    )
    _draw_box(
        ax, 6.45, 2.95, 1.95, 1.08,
        "LIF Spike Gate",
        "$s_{\\mathrm{DC}}[t]=\\Theta(u_{\\mathrm{DC}}-V_{\\mathrm{th}})$\nSoft Reset",
        fc="#f4f6f7", ec="#555555"
    )

    # Bottom branch: Complex Resonator + Dual Reset
    _draw_box(
        ax, 3.00, 1.48, 3.10, 1.12,
        "2nd-Order Complex RF",
        "$z^-[t]=\\rho_c e^{j\\omega_c}z^+[t-1]+x_{\\mathrm{RF}}[t]$\n$p_{\\mathrm{RF}}C$, 2 SRAM words",
        fc="#eefaf0", ec="#2ca02c"
    )
    _draw_box(
        ax, 6.45, 1.48, 1.95, 1.12,
        "RF Spike Gate",
        "$s_{\\mathrm{RF}}[t]=\\Theta(u^--V_{\\mathrm{th}})$\nSigmoid SG ($\\alpha=4$)",
        fc="#fdf0f0", ec="#d62728"
    )
    # Dual reset box with generous width/height so title & formula sit cleanly inside
    dr_box = FancyBboxPatch(
        (2.82, 0.34), 5.76, 0.84, boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor="#f8f9fa", edgecolor="#7f8c8d", linewidth=1.1
    )
    ax.add_patch(dr_box)
    ax.text(5.70, 0.93, "Phase-Coherent Dual Reset (Hidden) / Reset-Free (Term.)",
            ha="center", va="center", fontsize=5.5, fontweight="bold", color="#1a252f")
    ax.text(5.70, 0.56, "$u^+[t]=u^-[t]-s[t]V_{\\mathrm{th}}$   |   $v^+[t]=v^-[t](1-\\lambda s[t]),\\;\\lambda=0.5$",
            ha="center", va="center", fontsize=5.4, color="#34495e")

    # Concat box
    _draw_box(
        ax, 8.80, 1.95, 1.28, 1.28,
        "Concat", "$[s_{\\mathrm{DC}}, s_{\\mathrm{RF}}]$\n(Hidden)",
        fc="#eef5fc", ec="#1f77b4"
    )

    # 3. O(1) Quadrature I/Q Readout
    ro_bg = FancyBboxPatch(
        (10.68, 0.42), 4.78, 3.92, boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="#faf7fd", edgecolor="#8e44ad", linewidth=1.15
    )
    ax.add_patch(ro_bg)
    ax.text(
        13.07, 4.13, "$O(1)$ I/Q Readout (Terminal)",
        ha="center", va="center", fontsize=7.0, fontweight="bold", color="#4a235a"
    )

    _draw_box(
        ax, 10.88, 2.62, 2.42, 1.02,
        "DC State", "$u_{\\mathrm{DC}}[t]$ (signed)\nor $|u_{\\mathrm{DC}}[t]|$",
        fc="#ffffff", ec="#7f8c8d"
    )
    _draw_box(
        ax, 10.88, 0.86, 2.42, 1.26,
        "I/Q Envelope",
        "$\\sqrt{u^2+v^2}$ or $\\alpha\\beta$:\n$\\max(|u|,|v|)+\\frac{3}{8}\\min(|u|,|v|)$",
        fc="#ffffff", ec="#2ca02c"
    )
    _draw_box(
        ax, 13.56, 1.62, 1.72, 1.48,
        "Global Pool\n+ Linear",
        "$\\frac{1}{T}\\sum_t [u_{\\mathrm{DC}}, E_{\\mathrm{RF}}]$\n$O(1)$ Params",
        fc="#f3eefc", ec="#8e44ad"
    )

    # Arrows
    _arrow(ax, 2.49, 2.59, 2.98, 3.49, color="#555555")
    _arrow(ax, 2.49, 2.59, 2.98, 2.04, color="#2ca02c")
    _arrow(ax, 6.12, 3.49, 6.43, 3.49, color="#555555")
    _arrow(ax, 6.12, 2.04, 6.43, 2.04, color="#2ca02c")
    _arrow(ax, 7.42, 1.46, 7.42, 1.20, color="#d62728")
    _arrow(ax, 4.55, 1.20, 4.55, 1.46, color="#2ca02c")

    _arrow(ax, 8.42, 3.49, 8.78, 2.75, color="#555555")
    _arrow(ax, 8.42, 2.04, 8.78, 2.38, color="#d62728")

    _arrow(ax, 10.10, 2.75, 10.86, 3.13, color="#555555")
    _arrow(ax, 10.10, 2.38, 10.86, 1.49, color="#2ca02c")
    _arrow(ax, 13.32, 3.13, 13.54, 2.55, color="#7f8c8d")
    _arrow(ax, 13.32, 1.49, 13.54, 2.15, color="#2ca02c")

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(os.path.join(OUT_DIR, "fig_architecture.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig1():
    with open(os.path.join("results", "v2_hybrid50_retention.json")) as f:
        ret = json.load(f)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 3.15), dpi=300, constrained_layout=True)

    # Panel (a): Analytical Bode magnitude
    omega = np.linspace(0, math.pi, 400)
    z = np.exp(1j * omega)
    beta = 0.8
    h_lif = 1.0 / np.abs(1.0 - beta / z)
    ax1.plot(omega, 20 * np.log10(h_lif / h_lif[0]), color="#555555", lw=1.6, ls="--", label="LIF ($\\beta=0.8$)")

    rho = 0.9
    for wc, col, lbl in [
        (0.5, "#1f77b4", "RF ($\\omega_c=0.5$)"),
        (1.5, "#2ca02c", "RF ($\\omega_c=1.5$)"),
        (2.5, "#d62728", "RF ($\\omega_c=2.5$)"),
    ]:
        num = 1.0 - (rho * math.cos(wc)) / z
        den = 1.0 - (2 * rho * math.cos(wc)) / z + (rho**2) / (z**2)
        h_rf = np.abs(num / den)
        ax1.plot(omega, 20 * np.log10(h_rf), color=col, lw=1.4, label=lbl)

    ax1.axhline(0, color="#aaaaaa", lw=0.7, ls=":")
    ax1.set_ylim(-23, 18)
    ax1.set_xticks([0, math.pi / 4, math.pi / 2, 3 * math.pi / 4, math.pi])
    ax1.set_xticklabels(["$0$", "$\\pi/4$", "$\\pi/2$", "$3\\pi/4$", "$\\pi$"])
    ax1.set_xlabel("Normalized Frequency $\\Omega$ (rad/sample)")
    ax1.set_ylabel("Gain (dB)")
    ax1.set_title("(a) Subthreshold Frequency Response", pad=26)
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=6.5)

    # Panel (b): v2 16-Layer Temporal Retention (with Hybrid-50)
    models = ["lif", "twostate", "maxformer", "hybrid_50", "rf_nospatial"]
    labels = ["LIF", "TwoState", "MaxFormer", "Hybrid-50", "Pure RF"]
    cols = ["#555555", "#8c564b", "#ff7f0e", "#1f77b4", "#d62728"]
    t_means = [ret[m]["16"]["r_temp_mean"] for m in models]
    t_stds = [ret[m]["16"]["r_temp_std"] for m in models]

    x = np.arange(len(models))
    bars = ax2.bar(x, t_means, 0.55, yerr=t_stds, capsize=2.5, color=cols, alpha=0.88)
    for b, val, std in zip(bars, t_means, t_stds):
        ax2.text(
            b.get_x() + b.get_width() / 2, val + std + 0.015,
            f"{val:.3f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold"
        )
    ax2.set_ylim(0, 0.65)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=6.8)
    ax2.set_ylabel("16-Layer Retention $\\bar{\\mathcal{R}}_{16}^{\\mathrm{temp}}$")
    ax2.set_title("(b) 16-Layer Temporal Retention (3 Seeds)")

    fig.align_ylabels([ax1, ax2])
    fig.savefig(os.path.join(OUT_DIR, "fig1_biquad_and_retention.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig4_poles_and_energy():
    with open(os.path.join("results", "exp8_filterbank_diagnostics.json")) as f:
        exp8 = json.load(f)
    with open(os.path.join("results", "v2_motion_freq_v2_energy.json")) as f:
        mf = json.load(f)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 3.15), dpi=300, constrained_layout=True)

    # Panel (a): Initialized vs Trained Resonant Frequency Distribution
    rf = exp8["rf_nospatial"]
    bins = np.linspace(0, math.pi, 13)
    ax1.hist(rf["init_omegas"], bins=bins, alpha=0.45, color="#1f77b4", edgecolor="#1f77b4", label="Initialized $\\omega_c$")
    ax1.hist(rf["trained_omegas"], bins=bins, alpha=0.75, color="#d62728", histtype="step", lw=1.8, label="Trained $\\omega_c$")
    ax1.set_xticks([0, math.pi / 4, math.pi / 2, 3 * math.pi / 4, math.pi])
    ax1.set_xticklabels(["$0$", "$\\pi/4$", "$\\pi/2$", "$3\\pi/4$", "$\\pi$"])
    ax1.set_xlabel("Resonant Frequency $\\omega_c$ (rad/sample)")
    ax1.set_ylabel("Channel Count")
    ax1.set_title("(a) Filterbank Specialization (No Collapse)", pad=18)
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=6.5)

    # Panel (b): Unified 10 pJ R+W 45nm Compute + SRAM Energy Breakdown (D=8)
    keys = ["lif", "hybrid_stage", "hybrid_50", "rf_nospatial", "brf"]
    labels = ["LIF", "Hyb-Stg", "Hyb-50", "Pure RF", "BRF"]
    tots = [mf[k]["8"]["total_uj_mean"] for k in keys]
    srams = [mf[k]["8"]["sram_uj_mean"] for k in keys]
    comps = [t - s for t, s in zip(tots, srams)]

    x = np.arange(len(keys))
    ax2.bar(x, comps, color="#1f77b4", alpha=0.88, width=0.52, label="Compute (Syn+Soma)")
    ax2.bar(x, srams, bottom=comps, color="#ff7f0e", alpha=0.88, width=0.52, label="State SRAM (10 pJ R+W)")
    for xi, tot in zip(x, tots):
        ax2.text(xi, tot + 1.0, f"{tot:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax2.set_ylim(0, max(tots) * 1.18)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=6.8)
    ax2.set_ylabel("45 nm Energy ($\\mu$J)")
    ax2.set_title("(b) $D=8$ Unified 10 pJ R+W Energy Breakdown", pad=18)
    ax2.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=6.3)

    fig.align_ylabels([ax1, ax2])
    fig.savefig(os.path.join(OUT_DIR, "fig4_poles_and_energy.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig_pareto_d8_d12():
    with open(os.path.join("results", "v2_motion_freq_v2_energy.json")) as f:
        mf = json.load(f)
    with open(os.path.join("results", "p2_orthogonal_synergy.json")) as f:
        syn = json.load(f)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 3.15), dpi=300, constrained_layout=True)

    # Panel (a): D=8 p_RF Pareto (Unified v2 10pJ Energy)
    pts = [
        ("lif", "#555555", "o", "LIF ($0\\%$)"),
        ("hybrid_25", "#2ca02c", "^", "Hybrid-25"),
        ("hybrid_stage", "#9467bd", "D", "Hybrid-Stage"),
        ("hybrid_50", "#1f77b4", "s", "Hybrid-50"),
        ("hybrid_75", "#17becf", "P", "Hybrid-75"),
        ("rf_nospatial", "#d62728", "*", "Pure RF ($100\\%$)"),
    ]
    xs, ys = [], []
    for k, col, mk, lbl in pts:
        v = mf[k]["8"]
        xs.append(v["total_uj_mean"])
        ys.append(v["test_acc_mean"])
        ms = 9.0 if mk == "*" else 5.8
        ax1.errorbar(v["total_uj_mean"], v["test_acc_mean"], yerr=v["test_acc_std"],
                     fmt=mk, color=col, ms=ms, capsize=2.5, label=lbl)
    ax1.plot(xs, ys, color="#1f77b4", lw=1.0, ls="--", alpha=0.5)

    for k, col, mk, lbl in [("MaxPool-LIF", "#ff7f0e", "v", "MaxPool-LIF")]:
        v = syn[k]
        ax1.errorbar(v["total_uj_mean"], v["exp6_acc_mean"], yerr=v["exp6_acc_std"],
                     fmt=mk, color=col, ms=5.8, capsize=2.5, label=lbl)
    ax1.set_xlabel("45 nm CMOS Energy ($\\mu$J / sample, 10 pJ R+W)")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("(a) $D=8$ $p_{\\mathrm{RF}}$ Pareto", pad=34)
    ax1.set_ylim(78, 103)
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=5.8, columnspacing=0.8, handletextpad=0.3)

    # Panel (b): D=12 Accuracy vs 45nm Energy (Unified v2 EnergyMeter)
    d12_styles = [
        ("lif", "LIF", "#555555", "o"),
        ("brf", "BRF", "#9467bd", "D"),
        ("hybrid_stage", "Hybrid-Stage", "#2ca02c", "^"),
        ("hybrid_50", "Hybrid-50", "#1f77b4", "s"),
        ("rf_nospatial", "Pure RF", "#d62728", "*"),
    ]
    for k, lbl, col, mk in d12_styles:
        v = mf[k]["12"]
        ms = 9.0 if mk == "*" else 6.0
        ax2.errorbar(v["total_uj_mean"], v["test_acc_mean"], yerr=v["test_acc_std"],
                     fmt=mk, color=col, ms=ms, capsize=2.5, label=lbl)
    h50 = mf["hybrid_50"]["12"]
    ax2.annotate(
        f"{h50['test_acc_mean']:.1f}%\n({h50['total_uj_mean']:.1f} $\\mu$J)",
        xy=(h50["total_uj_mean"], h50["test_acc_mean"]),
        xytext=(h50["total_uj_mean"] + 2.5, h50["test_acc_mean"] - 10.5),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.1),
        fontsize=6.5, color="#1f77b4", fontweight="bold"
    )
    ax2.set_xlabel("45 nm CMOS Energy ($\\mu$J / sample, 10 pJ R+W)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_title("(b) $D=12$ Accuracy vs. Energy Pareto", pad=26)
    ax2.set_ylim(72, 103)
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=6.0, columnspacing=0.9, handletextpad=0.4)

    fig.align_ylabels([ax1, ax2])
    fig.savefig(os.path.join(OUT_DIR, "fig_pareto_d8_d12.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig_shd_iq_shift():
    with open(os.path.join("results", "v2_shd_v2.json")) as f:
        shd = json.load(f)
    with open(os.path.join("results", "v2_shd_v2_terminal_check.json")) as f:
        tc = json.load(f)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 3.25), dpi=300, constrained_layout=True)
    shifts = [0, 2, 4, 8]
    cfgs = [
        (shd, "lif_mean", "LIF-Mean ($O(1)$)", "#555555", "--", "o"),
        (shd, "lif_abs_vmem", "LIF-$|V_{\\mathrm{mem}}|$", "#8c564b", ":", "v"),
        (shd, "rf_1d_mean", "RF-Mean ($O(1)$)", "#ff7f0e", "-.", "^"),
        (shd, "rf_1d_flatten", "RF-Flatten ($5{\\times}$)", "#d62728", "-", "X"),
        (shd, "prf_iq", "PRF I/Q ($O(1)$)", "#9467bd", "--", "D"),
        (tc, "hybrid_50_signed_noreset_iq_ab", "Hybrid-50 Signed $\\alpha\\beta$", "#2ca02c", "-", "P"),
        (tc, "hybrid_50_signed_prf_iq_ab", "Hybrid-50+PRF Signed $\\alpha\\beta$", "#1f77b4", "-", "s"),
    ]
    for src, k, lbl, col, ls, mk in cfgs:
        runs = src[k]["runs"]
        means = [float(np.mean([r[f"shift_{s}"] for r in runs])) for s in shifts]
        stds = [float(np.std([r[f"shift_{s}"] for r in runs])) for s in shifts]
        ax1.errorbar(shifts, means, yerr=stds, color=col, ls=ls, marker=mk,
                     markersize=4.8, lw=1.35, capsize=2.0, label=lbl)
    ax1.set_xticks(shifts)
    ax1.set_ylim(68, 91)
    ax1.set_xlabel("Temporal Shift (steps)")
    ax1.set_ylabel("SHD Test Acc (%)")
    ax1.set_title("(a) SHD Shift-Invariance (3 Seeds)", pad=44)
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01),
               ncol=2, fontsize=5.6, columnspacing=0.8, handletextpad=0.4)

    # Panel (b): Shift-8 Acc vs Readout Params
    for src, k, lbl, col, _, mk in cfgs:
        runs = src[k]["runs"]
        s8_m = float(np.mean([r["shift_8"] for r in runs]))
        s8_s = float(np.std([r["shift_8"] for r in runs]))
        ro = src[k]["ro_params"]
        ax2.errorbar(ro, s8_m, yerr=s8_s, fmt=mk, color=col, ms=6.2, capsize=2.5, label=lbl)
    ax2.set_xscale("log")
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_xticks([5140, 10000, 25620])
    ax2.set_xticklabels(["5.1k ($O(1)$)", "10k", "25.6k ($5{\\times}$)"])
    ax2.set_xlim(3800, 34000)
    ax2.set_ylim(68, 91)
    ax2.set_xlabel("Readout Parameters")
    ax2.set_ylabel("Shift-8 Acc (%)")
    ax2.set_title("(b) $O(1)$ Readout Efficiency at Shift 8")
    ax2.grid(True, ls=":", alpha=0.45)

    fig.align_ylabels([ax1, ax2])
    fig.savefig(os.path.join(OUT_DIR, "fig_shd_iq_shift.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig_dvs_gesture():
    with open(os.path.join("results", "v2_dvs_gesture.json")) as f:
        dvs = json.load(f)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 3.15), dpi=300, constrained_layout=True)
    depths = [4, 8, 12]
    styles = [
        ("lif", "LIF", "#555555", "--", "o"),
        ("brf", "BRF", "#9467bd", "-.", "D"),
        ("hybrid_stage", "Hybrid-Stage", "#2ca02c", "-", "^"),
        ("hybrid_50", "Hybrid-50", "#1f77b4", "-", "s"),
        ("rf_nospatial", "Pure RF", "#d62728", "-", "*"),
    ]
    for k, lbl, col, ls, mk in styles:
        means = [dvs[k][str(d)]["test_acc_mean"] for d in depths]
        stds = [dvs[k][str(d)]["test_acc_std"] for d in depths]
        ms = 8.5 if mk == "*" else 5.5
        ax1.errorbar(depths, means, yerr=stds, color=col, ls=ls, marker=mk,
                     markersize=ms, lw=1.4, capsize=2.5, label=lbl)
    ax1.set_xticks(depths)
    ax1.set_ylim(64, 92)
    ax1.set_xlabel("Network Depth $D$ (Layers)")
    ax1.set_ylabel("DVS128 Accuracy (%)")
    ax1.set_title("(a) DVS128-Gesture Depth Scaling (3 Seeds)", pad=26)
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01),
               ncol=3, fontsize=5.8, columnspacing=0.8, handletextpad=0.4)

    # Panel (b): D=8 Shift-1 vs Flicker (raw 0.25)
    x = np.arange(len(styles))
    w = 0.35
    sh1 = [float(np.mean([r["shift_1"] for r in dvs[k]["8"]["runs"]])) for k, *_ in styles]
    flk = [float(np.mean([r["flicker_raw_0.25"] for r in dvs[k]["8"]["runs"]])) for k, *_ in styles]
    ax2.bar(x - w / 2, sh1, w, color="#1f77b4", alpha=0.88, label="Causal Shift $\\Delta t=1$")
    ax2.bar(x + w / 2, flk, w, color="#ff7f0e", alpha=0.88, label="Flicker ($A=0.25$)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["LIF", "BRF", "Hyb-Stg", "Hyb-50", "Pure RF"], fontsize=6.8)
    ax2.set_ylim(0, 95)
    ax2.set_ylabel("$D=8$ Acc (%)")
    ax2.set_title("(b) $D=8$ Shift & Flicker Robustness", pad=18)
    ax2.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=6.3)

    fig.align_ylabels([ax1, ax2])
    fig.savefig(os.path.join(OUT_DIR, "fig_dvs_gesture.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig_causal_probes():
    with open(os.path.join("results", "causal_knockout_controls.json")) as f:
        ck = json.load(f)
    with open(os.path.join("results", "v2_flicker_5seed.json")) as f:
        fl = json.load(f)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 3.55), dpi=300, constrained_layout=True,
                                   gridspec_kw={"height_ratios": [1.15, 1.0]})

    # Panel (a): Band vs. Matched-Random Per-Frequency Double-Dissociation Heatmap (Single Mid Layer idx=4)
    sm = ck["single_mid_layer"]
    freqs = ["omega_0.4", "omega_1.0", "omega_1.8", "omega_2.7"]
    mat = np.array([
        [sm["baseline_per_freq"][f] for f in freqs],
        [sm["bands"]["low_0_0.8"]["per_freq"][f] for f in freqs],
        [sm["random_controls"]["low_0_0.8"]["per_freq"][f]["mean"] for f in freqs],
        [sm["bands"]["high_1.6_pi"]["per_freq"][f] for f in freqs],
        [sm["random_controls"]["high_1.6_pi"]["per_freq"][f]["mean"] for f in freqs],
    ])
    row_labels = [
        "Baseline (98.8%)",
        "Low [0,0.8) KO (11.2%)",
        "Rand-Low 5/16 (41.4%)",
        "High [1.6,π] KO (13.1%)",
        "Rand-High 8/16 (27.9%)",
    ]
    col_labels = ["$\\omega=0.4$", "$\\omega=1.0$", "$\\omega=1.8$", "$\\omega=2.7$"]

    im = ax1.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax1.set_xticks(np.arange(4))
    ax1.set_xticklabels(col_labels, fontsize=6.8)
    ax1.set_yticks(np.arange(5))
    ax1.set_yticklabels(row_labels, fontsize=6.3)
    for i in range(5):
        for j in range(4):
            val = mat[i, j]
            txt_col = "white" if val > 55 else "#111111"
            ax1.text(j, i, f"{val:.1f}%", ha="center", va="center", fontsize=6.4,
                     fontweight="bold", color=txt_col)
    ax1.set_title("(a) Band vs. Random Knockout ($D=8$, Layer 4)", pad=6)

    # Panel (b): 5-Seed Flicker Amplitude Curve (D=8 Motion-Freq)
    amps = [0.0, 0.1, 0.25, 0.5]
    for k, lbl, col, ls, mk in [
        ("lif", "LIF", "#555555", "--", "o"),
        ("hybrid_50", "Hybrid-50", "#1f77b4", "-", "s"),
        ("rf_nospatial", "Pure RF", "#d62728", "-", "*"),
    ]:
        means = [fl[k]["summary"][str(a)]["mean"] for a in amps]
        stds = [fl[k]["summary"][str(a)]["std"] for a in amps]
        ms = 8.5 if mk == "*" else 5.5
        ax2.errorbar(amps, means, yerr=stds, color=col, ls=ls, marker=mk,
                     markersize=ms, lw=1.5, capsize=2.5, label=lbl)
    ax2.set_xticks(amps)
    ax2.set_ylim(0, 108)
    ax2.set_xlabel("50/60 Hz Flicker Amplitude ($\\omega=1.25$ rad/step)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_title("(b) $D=8$ Motion-Freq Flicker (5 Seeds)", pad=18)
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=6.5)

    fig.align_ylabels([ax1, ax2])
    fig.savefig(os.path.join(OUT_DIR, "fig_causal_probes.pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig_arch()
    make_fig4_poles_and_energy()
    make_fig_pareto_d8_d12()
    make_fig_shd_iq_shift()
    make_fig_causal_probes()
    make_fig_dvs_gesture()
    print("Generated 7 vector figures in paper/figures/")
