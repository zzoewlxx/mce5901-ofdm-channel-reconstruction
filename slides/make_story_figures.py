#!/usr/bin/env python3
"""Generate 4 authentic data-driven storytelling figures for the Group 12 slides.

Uses ONLY training/validation data for exploratory channel/spectrum visuals
(never fits or tunes anything on test run 0057; run 0057 is plotted solely as
the trajectory geometry in the room map and via frozen test records in s_pareto).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BG = "#FAF9F5"
INK = "#141D2E"
MUTED = "#5A6577"
EMERALD = "#0A7A5A"
TEAL = "#2563EB"
CORAL = "#D94E28"
AMBER = "#D97706"
GRID = "#E6E8EC"


def setup_rc() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "axes.edgecolor": "#CBD2DC",
        "axes.linewidth": 0.9,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "savefig.dpi": 220,
    })


def make_demo_waveform(z, out_path: Path) -> None:
    """Plot a real measured 64-sc channel snapshot + 8 noisy pilots (5 dB) + Linear vs LMMSE."""
    runs = z["run"]
    csi = z["csi"]
    qual = z["quality"]

    train_mask = np.isin(runs, [53, 54, 55])
    H_tr = csi[train_mask].reshape(-1, 64)
    q_tr = qual[train_mask].reshape(-1)
    H_tr = H_tr[q_tr <= -30.0]

    scale = float(np.sqrt(np.mean(np.abs(H_tr) ** 2)))
    H_tr = H_tr / scale

    mu = H_tr.mean(axis=0)
    Hc = H_tr - mu
    C = (Hc.conj().T @ Hc) / len(Hc)

    # Pick a clean validation snapshot with clear smooth variation
    val_idx = np.where(runs == 56)[0]
    best_h = None
    best_score = -1.0
    for snap in val_idx[::37]:
        for ant in range(0, 32, 4):
            if qual[snap, ant] <= -38.0:
                h = csi[snap, ant] / scale
                span = np.ptp(h.real)
                power = np.mean(np.abs(h) ** 2)
                if 0.9 < power < 1.7 and span > best_score:
                    best_score = span
                    best_h = h
    h_true = best_h

    pilots = np.round(np.linspace(0, 63, 8)).astype(int)
    rng = np.random.default_rng(7)
    snr_db = 8.0
    sigma2 = 10.0 ** (-snr_db / 10.0)
    noise = np.sqrt(sigma2 / 2.0) * (rng.standard_normal(len(pilots)) + 1j * rng.standard_normal(len(pilots)))
    y = h_true[pilots] + noise

    sc = np.arange(64)
    h_lin = np.interp(sc, pilots, y.real) + 1j * np.interp(sc, pilots, y.imag)

    Cpp = C[np.ix_(pilots, pilots)]
    Cfp = C[:, pilots]
    h_lmmse = mu + Cfp @ np.linalg.solve(Cpp + sigma2 * np.eye(len(pilots)), y - mu[pilots])

    fig = plt.figure(figsize=(8.4, 5.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[4.2, 1.1], hspace=0.34)
    ax = fig.add_subplot(gs[0])
    axp = fig.add_subplot(gs[1])

    ax.grid(True, color=GRID, linewidth=0.8)
    ax.plot(sc, h_true.real, color=INK, linewidth=2.8, label="Measured CSI (ground truth)", zorder=3)
    ax.plot(sc, h_lin.real, color="#5B9BD5", linewidth=2.0, linestyle="--", label="Linear interpolation", zorder=2)
    ax.plot(sc, h_lmmse.real, color=EMERALD, linewidth=2.8, label="LMMSE (training covariance)", zorder=4)
    ax.scatter(pilots, y.real, color=CORAL, s=74, marker="X", zorder=5, label="8 noisy pilots (SNR = 8 dB)")

    # Add generous vertical padding so legend and annotation never touch curves
    ymin = min(float(y.real.min()), float(h_true.real.min()))
    ymax = max(float(y.real.max()), float(h_true.real.max()))
    pad = 0.22 * (ymax - ymin)
    ax.set_ylim(ymin - pad * 1.45, ymax + pad * 0.85)

    # Annotate the pilot with largest error, cleanly in upper-right open whitespace
    ax.annotate(
        "Linear interp.\ntracks pilot noise",
        xy=(45, float(y.real[5])),
        xytext=(33, -0.74),
        fontsize=10.2,
        color=CORAL,
        fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.4, connectionstyle="arc3,rad=0.15"),
    )

    ax.set_ylabel("Re(h)  [normalized]", fontsize=11.5, fontweight="semibold")
    ax.set_xlim(-1.5, 64.5)
    ax.set_title("Real DICHASUS snapshot (val run 0056): denoising + interpolation", fontsize=12.2, fontweight="semibold", loc="left", pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=9.8, ncol=2, loc="lower left")

    # Bottom pilot-density bar
    axp.set_xlim(-0.5, 63.5)
    axp.set_ylim(-0.5, 2.5)
    for row, n_p in enumerate([4, 8, 16]):
        p_idx = np.round(np.linspace(0, 63, n_p)).astype(int)
        for k in range(64):
            color = EMERALD if k in p_idx else "#E5E7EB"
            axp.barh(row, 0.82, left=k - 0.41, height=0.62, color=color, edgecolor="none")
    axp.set_yticks([0, 1, 2])
    axp.set_yticklabels(["4 pilots", "8 pilots", "16 pilots"], fontsize=10.5, fontweight="semibold", color=INK)
    axp.set_xlabel("Subcarrier index inside 3.1 MHz block (sc 256–319)  ·  green = noisy pilot, gray = withheld", fontsize=9.8, color=MUTED)
    for sp in ["top", "right", "left"]:
        axp.spines[sp].set_visible(False)
    axp.tick_params(axis="y", length=0)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_room_map(z, out_path: Path) -> None:
    """Plot actual 2D LiDAR robot trajectories by split + clean vs pure-noise screening inset."""
    runs = z["run"]
    pos = z["pos"]
    csi = z["csi"]
    qual = z["quality"]

    fig = plt.figure(figsize=(8.2, 5.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.35, 1.35], hspace=0.38)
    ax = fig.add_subplot(gs[0])
    axq = fig.add_subplot(gs[1])

    tr = np.isin(runs, [53, 54, 55])
    va = runs == 56
    te = runs == 57

    ax.scatter(pos[tr, 0][::4], pos[tr, 1][::4], s=4, color="#CBD5E1", alpha=0.8, label="Train: runs 0053–0055\n(15,940 snapshots)", rasterized=True)
    ax.scatter(pos[va, 0][::3], pos[va, 1][::3], s=5, color=AMBER, alpha=0.82, label="Validation: run 0056\n(5,220 snapshots)", rasterized=True)
    ax.scatter(pos[te, 0][::3], pos[te, 1][::3], s=5, color=EMERALD, alpha=0.88, label="Test (evaluated once): run 0057\n(5,001 snapshots)", rasterized=True)

    # Point directly to the metallic barrier cutout in the middle of the room!
    ax.annotate(
        "Metallic barrier\n(blocks line-of-sight)",
        xy=(-2.4, -0.5),
        xytext=(0.35, -1.8),
        fontsize=10.5,
        fontweight="semibold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=1.0),
        arrowprops=dict(arrowstyle="->", color=INK, lw=1.5, connectionstyle="arc3,rad=-0.18"),
    )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-5.8, 4.4)
    ax.set_ylim(-3.3, 3.25)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.set_xlabel("LiDAR x position (m)", fontsize=10.8, fontweight="semibold")
    ax.set_ylabel("LiDAR y position (m)", fontsize=10.8, fontweight="semibold")
    ax.set_title("Actual vacuum-robot LiDAR map in the indoor NLOS room", fontsize=12.2, fontweight="semibold", loc="left", pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=9.6, markerscale=3.0, loc="upper right")

    # Bottom panel: clean vs screened pure-noise CSI magnitude from training run 53
    tr_idx = np.where(runs == 53)[0]
    bad_pair = None
    good_pair = None
    for s in tr_idx:
        for a in range(32):
            if bad_pair is None and qual[s, a] > -5.0:
                bad_pair = (s, a)
            if good_pair is None and qual[s, a] < -42.0 and np.mean(np.abs(csi[s, a]) ** 2) > 0:
                good_pair = (s, a)
        if bad_pair and good_pair:
            break

    sc = np.arange(64)
    h_good = np.abs(csi[good_pair]) / np.mean(np.abs(csi[good_pair]))
    h_bad = np.abs(csi[bad_pair]) / (np.mean(np.abs(csi[bad_pair])) + 1e-12)

    axq.grid(True, color=GRID, linewidth=0.7)
    axq.plot(sc, h_good, color=EMERALD, lw=2.3, label=f"Kept CSI (error {qual[good_pair]:.1f} dB)")
    axq.plot(sc, h_bad, color=CORAL, lw=1.6, alpha=0.92, label=f"Screened pure-noise glitch ({qual[bad_pair]:.1f} dB)")
    axq.set_xlim(0, 63)
    axq.set_ylim(-0.1, 3.1)
    axq.set_ylabel("|h| / mean", fontsize=10.5, fontweight="semibold")
    axq.set_xlabel("Subcarrier index (0–63)  ·  4th-order frequency-difference screening (> −30 dB) removes ~0.4% bad vectors", fontsize=9.6, color=MUTED)
    axq.spines["top"].set_visible(False)
    axq.spines["right"].set_visible(False)
    axq.legend(frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=9.4, ncol=2, loc="upper right")

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_spectrum(z, out_path: Path) -> None:
    """Compare training covariance cumulative energy: 64-sc frequency vs 32x16 joint channel."""
    runs = z["run"]
    csi = z["csi"]
    qual = z["quality"]

    tr = np.isin(runs, [53, 54, 55])

    H64 = csi[tr].reshape(-1, 64)
    q64 = qual[tr].reshape(-1)
    H64 = H64[q64 <= -30.0]
    H64c = H64 - H64.mean(axis=0)
    C64 = (H64c.conj().T @ H64c) / len(H64c)
    ev64 = np.maximum(np.sort(np.linalg.eigvalsh(C64).real)[::-1], 0.0)
    cum64 = 100.0 * np.cumsum(ev64) / np.sum(ev64)

    sub16 = np.round(np.linspace(0, 63, 16)).astype(int)
    clean_snap = tr & np.all(qual <= -30.0, axis=1)
    H512 = csi[clean_snap][:, :, sub16].reshape(-1, 512)
    H512c = H512 - H512.mean(axis=0)
    C512 = (H512c.conj().T @ H512c) / len(H512c)
    ev512 = np.maximum(np.sort(np.linalg.eigvalsh(C512).real)[::-1], 0.0)
    cum512 = 100.0 * np.cumsum(ev512) / np.sum(ev512)

    fig, ax = plt.subplots(figsize=(7.9, 5.2))
    k_max = 50
    ks = np.arange(1, k_max + 1)

    ax.grid(True, color=GRID, linewidth=0.8)
    ax.axhline(99.0, color="#94A3B8", linestyle=":", linewidth=1.2)
    ax.text(49.5, 97.4, "99% energy threshold", ha="right", va="top", fontsize=9.8, color=MUTED)

    ax.plot(ks, cum64[:k_max], color=EMERALD, linewidth=3.0, marker="o", markevery=[0, 1, 9], markersize=7,
            label="64-subcarrier block (single antenna)")
    ax.plot(ks, cum512[:k_max], color=CORAL, linewidth=3.0, marker="s", markevery=[4, 16, 27, 42], markersize=6.5,
            label="32 antennas × 16 subcarriers (512-dim joint)")

    # Place green box cleanly in upper-left/middle open space BELOW the green line & ABOVE the orange curve?
    # At x=2..8, orange is at 25..65%, so x=22..44, y=73..87 is wide open ABOVE nothing and BELOW 98%!
    ax.annotate(
        f"2 modes = {cum64[1]:.2f}%\n→ nearly a 2D linear subspace\n   (LMMSE leaves almost nothing)",
        xy=(2, cum64[1]),
        xytext=(21, 79),
        fontsize=10.4,
        fontweight="semibold",
        color=EMERALD,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor=EMERALD, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.6, connectionstyle="arc3,rad=0.14"),
    )

    m99 = int(np.searchsorted(cum512, 99.0) + 1)
    ax.annotate(
        f"{m99} modes for 99% energy\n→ curved spatial manifold\n   (room for local GMM priors)",
        xy=(m99, cum512[m99 - 1]),
        xytext=(24, 53),
        fontsize=10.4,
        fontweight="semibold",
        color=CORAL,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF7ED", edgecolor=CORAL, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.6, connectionstyle="arc3,rad=0.22"),
    )

    ax.set_xlim(0.5, k_max + 0.5)
    ax.set_ylim(25, 103.5)
    ax.set_xlabel("Number of covariance eigenmodes (ranked by energy)", fontsize=11.2, fontweight="semibold")
    ax.set_ylabel("Cumulative channel energy (%)", fontsize=11.2, fontweight="semibold")
    ax.set_title("Training covariance spectrum: why frequency is linear, but space is not", fontsize=12.2, fontweight="semibold", loc="left", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=10.2, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_pareto(test_json_path: Path, out_path: Path) -> None:
    """Plot Accuracy Gain over Joint LMMSE (8x4 @ 20 dB) vs Single-Core CPU Latency (log us)."""
    r = json.load(open(test_json_path, encoding="utf-8"))
    j20 = r["metrics"]["joint"]["8ant x 4sc"]["20"]

    g_mlp = j20["jmlp@mean_gain_over_lmmse_db"]["value"]
    g_res = j20["jresidual@mean_gain_over_lmmse_db"]["value"]
    g_gmm = j20["gmm@mean_gain_over_lmmse_db"]["value"]

    pts = [
        ("Joint LMMSE (132k)", 12.4, 0.0, EMERALD, "D", (12, 12), "left"),
        ("Joint MLP (789k)", 43.5, g_mlp, CORAL, "^", (-12, -16), "right"),
        ("Joint Res-MLP (954k)", 65.8, g_res, TEAL, "s", (0, 14), "center"),
        ("GMM, K = 64 (8.39M)", 763.0, g_gmm, INK, "*", (6, -38), "right"),
    ]

    fig, ax = plt.subplots(figsize=(6.6, 4.7))
    ax.set_xscale("log")
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.grid(True, which="minor", color="#F1F3F6", linewidth=0.5)
    ax.axhline(0.0, color=EMERALD, linestyle="--", linewidth=1.2, alpha=0.7)

    # Pareto frontier
    ax.plot([12.4, 65.8, 763.0], [0.0, g_res, g_gmm], color="#94A3B8", linestyle=":", linewidth=1.8, zorder=1)

    for label, lat, gain, color, marker, offset, ha in pts:
        size = 240 if marker == "*" else 120
        ax.scatter(lat, gain, color=color, marker=marker, s=size, zorder=4, edgecolors="#FFFFFF", linewidths=1.2)
        lat_str = f"{lat:.0f} µs" if lat >= 100 else f"{lat:.1f} µs"
        ax.annotate(
            f"{label}\n{gain:+.2f} dB · {lat_str}",
            xy=(lat, gain),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            fontsize=9.6,
            fontweight="semibold",
            color=color,
        )

    # Clean horizontal cost span arrow at y = 2.0 (completely clear of all labels!)
    ax.annotate(
        "",
        xy=(763.0, 2.0),
        xytext=(12.4, 2.0),
        arrowprops=dict(arrowstyle="<->", color=CORAL, lw=1.6),
    )
    ax.text(
        97.0,
        2.25,
        "61× slower · 64× MACs",
        ha="center",
        va="bottom",
        fontsize=10.2,
        fontweight="semibold",
        color=CORAL,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF7ED", edgecolor=CORAL, lw=0.9),
    )

    ax.set_xlim(6.5, 1300)
    ax.set_ylim(-0.8, 6.4)
    ax.set_xlabel("Single-core CPU latency per snapshot (µs, log scale)", fontsize=10.8, fontweight="semibold")
    ax.set_ylabel("Gain over Joint LMMSE at 8×4, 20 dB (dB)", fontsize=10.8, fontweight="semibold")
    ax.set_title("The compute bill: accuracy vs. latency", fontsize=12.0, fontweight="semibold", loc="left", pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_rc()
    repo = Path(__file__).resolve().parent.parent
    fig_dir = Path(__file__).resolve().parent / "fig"
    npz_path = repo / "data" / "processed" / "dichasus005x_sc256-319.npz"
    test_json = repo / "results" / "20261126-2240_auto_test-0057" / "run.json"

    z = np.load(npz_path)
    make_demo_waveform(z, fig_dir / "s_demo_waveform.png")
    make_room_map(z, fig_dir / "s_room_map.png")
    make_spectrum(z, fig_dir / "s_spectrum.png")
    make_pareto(test_json, fig_dir / "s_pareto.png")
    print("All 4 polished figures generated successfully.")


if __name__ == "__main__":
    main()
