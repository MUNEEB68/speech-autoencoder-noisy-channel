"""Fit the PCA baseline on 20 ms training frames and choose the bit allocation per bitrate.

For each target bitrate (bits/frame = kbps*1000/50) we try bits-per-coefficient b in 3..10,
k = floor(bits_per_frame / b) components, and keep the (k, b) with the best validation SNR
on an error-free channel. Saves checkpoints/pca.npz.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aecodec import FRAME, FRAME_RATE  # noqa: E402
from aecodec.baselines import PCACodec  # noqa: E402
from aecodec.data import from_int16  # noqa: E402
from aecodec.metrics import snr_db  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--kbps", default="4,8,16")
    ap.add_argument("--max-frames", type=int, default=300000)
    ap.add_argument("--n-components", type=int, default=160)
    ap.add_argument("--out", default="checkpoints/pca.npz")
    a = ap.parse_args()

    rng = np.random.default_rng(0)
    train = np.load(Path(a.data) / "train.npy", mmap_mode="r")
    # sample frames straight from the memory-mapped file: never load the whole set
    # (the full 100 h set is ~10 GB as int16 and ~20 GB as float32)
    per_seg = train.shape[1] // FRAME
    n = min(a.max_frames, len(train) * per_seg)
    pick = np.sort(rng.choice(len(train) * per_seg, n, replace=False))
    seg, off = pick // per_seg, (pick % per_seg) * FRAME
    frames = np.empty((n, FRAME), np.float32)
    for j in range(0, n, 20000):
        s, o = seg[j : j + 20000], off[j : j + 20000]
        rows = np.asarray(train[np.unique(s)])
        idx = np.searchsorted(np.unique(s), s)
        frames[j : j + 20000] = from_int16(rows[idx[:, None], o[:, None] + np.arange(FRAME)])
    pca = PCA(n_components=a.n_components, random_state=0).fit(frames)
    mean, comps = pca.mean_.astype(np.float32), pca.components_.astype(np.float32)
    std = np.sqrt(pca.explained_variance_).astype(np.float32)
    print(f"fitted PCA on {len(frames)} frames; top-20 explain {pca.explained_variance_ratio_[:20].sum():.1%}")

    val = from_int16(np.load(Path(a.data) / "val.npy", mmap_mode="r")[:300]).reshape(-1)
    alloc, report = [], {}
    for kbps in [float(k) for k in a.kbps.split(",")]:
        bpf = int(round(kbps * 1000 / FRAME_RATE))
        best = None
        for b in range(3, 11):
            k = min(bpf // b, a.n_components)
            if k == 0:
                continue
            c = PCACodec(mean, comps, std, k, b)
            s = snr_db(val, c.transmit(val, None, "awgn", rng))
            report[f"{kbps:g}k_b{b}_k{k}"] = round(s, 2)
            if best is None or s > best[0]:
                best = (s, k, b)
        alloc.append((kbps, best[1], best[2]))
        print(f"{kbps:g} kbps: k={best[1]} components x {best[2]} bits -> val SNR {best[0]:.2f} dB")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, mean=mean, components=comps, std=std, alloc=np.array(alloc),
             explained=pca.explained_variance_ratio_)
    Path("results").mkdir(exist_ok=True)
    Path("results/pca_allocation_search.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
