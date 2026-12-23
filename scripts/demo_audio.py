"""Write before/after demo WAVs and a spectrogram comparison for a few test excerpts.

results/demo/clip{i}_{method}_{kbps}k_{condition}.wav
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aecodec import SR  # noqa: E402
from aecodec.baselines import PCACodec, align, corrupt, ff_decode, ff_encode, find_lag  # noqa: E402
from aecodec.channel import bit_channel  # noqa: E402
from aecodec.data import from_int16  # noqa: E402
from aecodec.metrics import pesq_wb  # noqa: E402
from aecodec.model import load_model  # noqa: E402

CONDS = [("clean", None), ("awgn", 8.0), ("awgn", 4.0), ("rayleigh", 10.0)]


def cond_name(ch, snr):
    return "noerrors" if snr is None else f"{ch}{snr:g}dB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kbps", type=float, default=8.0)
    ap.add_argument("--clips", default="0,1,2")
    ap.add_argument("--out", default="results/demo")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    X = from_int16(np.load("data/processed/test_eval.npy"))
    ae = load_model(f"checkpoints/ae_{a.kbps:g}k.pt")
    pca = PCACodec.load("checkpoints/pca.npz", a.kbps)
    spec_rows = []
    for ci in [int(c) for c in a.clips.split(",")]:
        x = X[ci]
        sf.write(out / f"clip{ci}_original.wav", x, SR)
        enc = {c: ff_encode(x, c, a.kbps) for c in ("mp3", "opus")}
        lag = {c: find_lag(x, ff_decode(d, c)) for c, d in enc.items()}
        for ch, snr in CONDS:
            rng = np.random.default_rng(ci)
            g = torch.Generator().manual_seed(ci)
            with torch.no_grad():
                b = ae.encode(torch.from_numpy(x)[None, None])
                if snr is not None:
                    b = bit_channel(b, torch.tensor([snr]), torch.tensor([ch == "rayleigh"]), g)
                outs = {"AE": ae.decode(b)[0, 0].numpy()}
            outs["PCA"] = pca.transmit(x, snr, ch, rng)
            for c, d in enc.items():
                outs["MP3" if c == "mp3" else "Opus"] = align(ff_decode(corrupt(d, c, snr, ch, rng), c), lag[c], len(x))
            for m, y in outs.items():
                y = np.clip(y, -1, 1)
                sf.write(out / f"clip{ci}_{m}_{a.kbps:g}k_{cond_name(ch, snr)}.wav", y, SR)
                if ci == 0 and (snr is None or snr == 4.0):
                    spec_rows.append((f"{m}, {cond_name(ch, snr)} (PESQ {pesq_wb(x, y):.2f})", y))
    # spectrogram figure for clip 0
    spec_rows = [("Original", X[0])] + sorted(spec_rows, key=lambda r: ("noerrors" not in r[0], r[0]))
    n = len(spec_rows)
    fig, axes = plt.subplots((n + 1) // 2, 2, figsize=(11, 1.9 * ((n + 1) // 2)), sharex=True, sharey=True)
    for ax, (title, y) in zip(axes.flat, spec_rows):
        ax.specgram(y + 1e-9, NFFT=512, Fs=SR, noverlap=384, cmap="magma", vmin=-120, vmax=-20)
        ax.set_title(title, fontsize=9)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("Hz")
    fig.tight_layout()
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(f"results/figures/spectrograms_{a.kbps:g}kbps.png", dpi=120)
    print(f"wrote demo WAVs to {out} and results/figures/spectrograms_{a.kbps:g}kbps.png")


if __name__ == "__main__":
    main()
