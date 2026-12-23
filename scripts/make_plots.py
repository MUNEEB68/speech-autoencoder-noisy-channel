"""Plots from results/eval_summary.csv and results/train_log_*.csv -> results/figures/*.png"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aecodec.channel import theoretical_ber  # noqa: E402

# fixed color per method (never cycled), plus a distinct marker so identity is not color-only
STYLE = {
    "AE": dict(color="#257de0", marker="o"),
    "Opus": dict(color="#f47230", marker="s"),
    "MP3": dict(color="#00b894", marker="^"),
    "PCA": dict(color="#f2a600", marker="D"),
    "AE (no channel training)": dict(color="#ee7fac", marker="v", linestyle="--"),
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
METRICS = [("pesq", "PESQ (wideband)"), ("stoi", "STOI"), ("snr", "Output SNR (dB)")]
CLEAN_X = 24  # where the error-free channel is drawn on the SNR axis

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 6, "figure.dpi": 130, "savefig.bbox": "tight",
})


def load_summary(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        r["kbps"] = float(r["kbps"])
        r["x"] = CLEAN_X if r["snr_db"] == "clean" else float(r["snr_db"])
        for k in ("pesq", "stoi", "snr"):
            r[k] = float(r[f"{k}_mean"])
    return rows


def series(rows, method, kbps, channel, metric):
    pts = sorted((r["x"], r[metric]) for r in rows if r["method"] == method and r["kbps"] == kbps
                 and (r["channel"] == channel or r["channel"] == "clean"))
    return np.array(pts) if pts else None


def snr_axis(ax):
    ticks = [0, 4, 8, 12, 16, 20, CLEAN_X]
    ax.set_xticks(ticks, [str(t) for t in ticks[:-1]] + ["no\nerrors"])
    ax.axvspan(21.5, 26, color="#f4f4f4", zorder=0, lw=0)


def fig_vs_snr(rows, kbps, out):
    methods = [m for m in STYLE if any(r["method"] == m and r["kbps"] == kbps for r in rows)]
    # codecs that cannot run at this rate are shown at their nearest supported rate
    extra = []
    if "MP3" not in methods and kbps < 8 and any(r["method"] == "MP3" and r["kbps"] == 8 for r in rows):
        extra.append(("MP3", 8.0))
    fig, axes = plt.subplots(len(METRICS), 2, figsize=(10, 9.5), sharex=True)
    for col, ch in enumerate(["awgn", "rayleigh"]):
        for row, (mk, label) in enumerate(METRICS):
            ax = axes[row, col]
            for m, kb in [(m, kbps) for m in methods] + extra:
                s = series(rows, m, kb, ch, mk)
                if s is None:
                    continue
                name = m if kb == kbps else f"{m} ({kb:g} kbps)"
                st = dict(STYLE[m])
                if kb != kbps:
                    st["linestyle"] = ":"
                ax.plot(s[:, 0], s[:, 1], label=name, **st)
            snr_axis(ax)
            if col == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.set_title(f"{'AWGN' if ch == 'awgn' else 'Rayleigh fading'} channel", color=TEXT)
            if row == len(METRICS) - 1:
                ax.set_xlabel("Channel SNR, Eb/N0 (dB)")
    for row in range(len(METRICS)):  # shared y per metric row
        lo = min(a.get_ylim()[0] for a in axes[row]); hi = max(a.get_ylim()[1] for a in axes[row])
        for a in axes[row]:
            a.set_ylim(lo, hi)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(lab), bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"Quality vs channel SNR at {kbps:g} kbps (BPSK, hard decisions)", y=1.06, color=TEXT)
    fig.savefig(out)
    plt.close(fig)


def fig_vs_bitrate(rows, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    conds = [("clean", "clean", "Error-free channel"), ("awgn", "8.0", "AWGN, 8 dB"), ("rayleigh", "12.0", "Rayleigh, 12 dB")]
    for ax, (ch, snr, title) in zip(axes, conds):
        for m, st in STYLE.items():
            pts = sorted((r["kbps"], r["pesq"]) for r in rows if r["method"] == m and r["channel"] == ch
                         and r["snr_db"] == snr)
            if pts:
                p = np.array(pts)
                ax.plot(p[:, 0], p[:, 1], label=m, **st)
                ax.annotate(f"{p[-1, 1]:.2f}", p[-1], xytext=(5, 0), textcoords="offset points",
                            va="center", fontsize=8, color=TEXT2)
        ax.set_xscale("log", base=2)
        ax.set_xticks([4, 8, 16], ["4", "8", "16"])
        ax.set_xlabel("Bitrate (kbps)")
        ax.set_title(title, color=TEXT)
    axes[0].set_ylabel("PESQ (wideband)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(lab), bbox_to_anchor=(0.5, 1.08))
    fig.savefig(out)
    plt.close(fig)


def fig_training(out):
    logs = sorted(Path("results").glob("train_log_*.csv"))
    if not logs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    colors = {"ae_4k": "#257de0", "ae_8k": "#f47230", "ae_16k": "#00b894", "ae_8k_nochan": "#ee7fac"}
    for p in logs:
        name = p.stem.replace("train_log_", "")
        d = list(csv.DictReader(open(p)))
        if not d:
            continue
        step = [int(r["step"]) for r in d]
        c = colors.get(name, "#6a4ce2")
        axes[0].plot(step, [float(r["train_loss"]) for r in d], color=c, label=name)
        axes[1].plot(step, [float(r["snr_clean"]) for r in d], color=c, label=f"{name} (no errors)")
        axes[1].plot(step, [float(r["snr_awgn4"]) for r in d], color=c, linestyle=":", label=f"{name} (AWGN 4 dB)")
    axes[0].set_title("Training loss (MSE + MR-STFT)", color=TEXT)
    axes[0].set_yscale("log")
    axes[1].set_title("Validation output SNR (dB)", color=TEXT)
    for a in axes:
        a.set_xlabel("Step")
    axes[0].legend()
    axes[1].legend(fontsize=7, ncol=2)
    fig.savefig(out)
    plt.close(fig)


def fig_ber(out):
    s = np.linspace(0, 20, 81)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.semilogy(s, [theoretical_ber(v, "awgn") for v in s], color="#257de0", label="AWGN")
    ax.semilogy(s, [theoretical_ber(v, "rayleigh") for v in s], color="#f47230", label="Rayleigh fading")
    ax.set_ylim(1e-6, 0.5)
    ax.set_xlabel("Channel SNR, Eb/N0 (dB)")
    ax.set_ylabel("Bit error rate (BPSK)")
    ax.legend()
    fig.savefig(out)
    plt.close(fig)


def main():
    fig_dir = Path("results/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_training(fig_dir / "training_curves.png")
    fig_ber(fig_dir / "ber_vs_snr.png")
    summ = Path("results/eval_summary.csv")
    if summ.exists():
        rows = load_summary(summ)
        for kb in sorted({r["kbps"] for r in rows if r["method"] == "AE"}):
            fig_vs_snr(rows, kb, fig_dir / f"quality_vs_snr_{kb:g}kbps.png")
        fig_vs_bitrate(rows, fig_dir / "pesq_vs_bitrate.png")
    print("figures in", fig_dir)


if __name__ == "__main__":
    main()
