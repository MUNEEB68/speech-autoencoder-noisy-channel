"""Evaluate every codec on the same test excerpts, the same bit channel and the same SNRs.

Methods:  AE (proposed, one checkpoint per bitrate) | PCA | MP3 (libmp3lame) | Opus (libopus)
Channels: BPSK over AWGN and Rayleigh fading, hard decisions, channel SNR (Eb/N0) sweep,
          plus an error-free ("clean") channel.
Metrics:  PESQ (wideband), STOI, SNR, MSE, RMSE   (per excerpt -> mean / std)

Outputs:  results/eval_raw.csv (per excerpt), results/eval_summary.csv (means),
          results/test_regression.csv (MSE/RMSE/SNR of AE & PCA over many test segments, clean channel)
"""
import argparse
import csv
import math
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aecodec.baselines import PCACodec, align, corrupt, ff_decode, ff_encode, find_lag, payload_kbps  # noqa: E402
from aecodec.channel import bit_channel, theoretical_ber  # noqa: E402
from aecodec.data import from_int16  # noqa: E402
from aecodec.metrics import all_metrics, snr_db  # noqa: E402
from aecodec.model import load_model  # noqa: E402

G = {}  # state shared with forked workers
CH_ID = {"clean": 0, "awgn": 1, "rayleigh": 2}


def conditions(channels, snrs):
    out = [("clean", None)]
    for ch in channels:
        out += [(ch, s) for s in snrs]
    return out


def sid(snr):
    """Non-negative integer id of a channel SNR (clean channel -> 999) for seeding."""
    return 999 if snr is None else int(round(snr * 10))


# Metric computation runs in worker processes
def w_metrics(job):
    i, est = job
    return all_metrics(G["X"][i], est)


def w_pca(job):
    kbps, ch, snr, i = job
    codec = G["pca"][kbps]
    rng = np.random.default_rng([1, int(kbps * 10), CH_ID[ch], sid(snr), i])
    y = codec.transmit(G["X"][i], snr, ch if ch != "clean" else "awgn", rng)
    return all_metrics(G["X"][i], y)


def w_ff_encode(job):
    codec, kbps, i = job
    x = G["X"][i]
    data = ff_encode(x, codec, kbps)
    lag = find_lag(x, ff_decode(data, codec))
    return data, lag, payload_kbps(data, codec, len(x) / 16000)


def w_ff(job):
    codec, kbps, ch, snr, i = job
    data, lag, _ = G["enc"][(codec, kbps, i)]
    rng = np.random.default_rng([2 + (codec == "opus"), int(kbps * 10), CH_ID[ch], sid(snr), i])
    rx = corrupt(data, codec, snr, ch, rng)
    y = align(ff_decode(rx, codec), lag, len(G["X"][i]))
    return all_metrics(G["X"][i], y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--ae", default="checkpoints/ae_4k.pt,checkpoints/ae_8k.pt,checkpoints/ae_16k.pt")
    ap.add_argument("--pca", default="checkpoints/pca.npz")
    ap.add_argument("--pca-kbps", default="4,8,16")
    ap.add_argument("--mp3-kbps", default="8,16")
    ap.add_argument("--opus-kbps", default="4,8,16")
    ap.add_argument("--channels", default="awgn,rayleigh")
    ap.add_argument("--snrs", default="0,2,4,6,8,10,12,15,20")
    ap.add_argument("--n-utts", type=int, default=100)
    ap.add_argument("--regression-segments", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    torch.set_num_threads(4)
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    X = from_int16(np.load(Path(a.data) / "test_eval.npy"))[: a.n_utts]
    G["X"] = X
    N = len(X)
    chans = [c for c in a.channels.split(",") if c]
    snrs = [float(s) for s in a.snrs.split(",")]
    conds = conditions(chans, snrs)
    parse = lambda s: [float(v) for v in s.split(",") if v]  # noqa: E731
    print(f"{N} excerpts x {X.shape[1] / 16000:.1f}s, {len(conds)} channel conditions", flush=True)

    raw = []  # dicts: method, kbps, actual_kbps, channel, snr, utt, metrics...

    def add(method, kbps, actual, ch, snr, results):
        for i, m in enumerate(results):
            raw.append(dict(method=method, kbps=kbps, actual_kbps=round(actual, 3), channel=ch,
                            snr_db="clean" if snr is None else snr, utt=i, **m))

    # Autoencoders: run the model here, compute metrics in the workers
    ae_models = []
    for path in [p for p in a.ae.split(",") if p]:
        if not Path(path).exists():
            print(f"skip missing {path}")
            continue
        m = load_model(path)
        name = "AE (no channel training)" if "nochan" in Path(path).stem else "AE"
        ae_models.append((name, m, path))
    with Pool(a.workers) as pool:
        for name, m, path in ae_models:
            t = time.time()
            with torch.no_grad():
                xt = torch.from_numpy(X).unsqueeze(1)
                bits = torch.cat([m.encode(xt[j : j + 10]) for j in range(0, N, 10)])
                for ch, snr in conds:
                    g = torch.Generator().manual_seed(CH_ID[ch] * 10000 + sid(snr))
                    if snr is None:
                        rx = bits
                    else:
                        rx = bit_channel(bits, torch.full((N,), snr), torch.full((N,), ch == "rayleigh"), g)
                    y = torch.cat([m.decode(rx[j : j + 10]) for j in range(0, N, 10)]).squeeze(1).numpy()
                    add(name, m.kbps, m.kbps, ch, snr, pool.map(w_metrics, list(enumerate(y))))
            print(f"{name} {m.kbps:g} kbps done in {time.time() - t:.0f}s", flush=True)

    # PCA
    if Path(a.pca).exists():
        G["pca"] = {k: PCACodec.load(a.pca, k) for k in parse(a.pca_kbps)}
        with Pool(a.workers) as pool:
            for kbps, codec in G["pca"].items():
                for ch, snr in conds:
                    add("PCA", kbps, codec.kbps, ch, snr, pool.map(w_pca, [(kbps, ch, snr, i) for i in range(N)]))
                print(f"PCA {kbps:g} kbps (k={codec.k}, {codec.bits} bits) done", flush=True)

    # MP3 / Opus via ffmpeg
    ff = [("mp3", k) for k in parse(a.mp3_kbps)] + [("opus", k) for k in parse(a.opus_kbps)]
    enc_jobs = [(c, k, i) for c, k in ff for i in range(N)]
    with Pool(a.workers) as pool:
        G["enc"] = dict(zip(enc_jobs, pool.map(w_ff_encode, enc_jobs)))
    with Pool(a.workers) as pool:
        for codec, kbps in ff:
            actual = float(np.mean([G["enc"][(codec, kbps, i)][2] for i in range(N)]))
            for ch, snr in conds:
                add(codec.upper() if codec == "mp3" else "Opus", kbps, actual, ch, snr,
                    pool.map(w_ff, [(codec, kbps, ch, snr, i) for i in range(N)]))
            print(f"{codec} {kbps:g} kbps (actual payload {actual:.2f} kbps) done", flush=True)

    # Write results
    keys = ["pesq", "stoi", "snr", "mse", "rmse"]
    with open(out / "eval_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw[0].keys()))
        w.writeheader()
        w.writerows(raw)
    groups = defaultdict(list)
    for r in raw:
        groups[(r["method"], r["kbps"], r["actual_kbps"], r["channel"], r["snr_db"])].append(r)
    with open(out / "eval_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "kbps", "actual_kbps", "channel", "snr_db", "ber", "n"] +
                   [f"{k}_{s}" for k in keys for s in ("mean", "std")])
        for (meth, kb, act, ch, snr), rows in groups.items():
            ber = 0.0 if snr == "clean" else theoretical_ber(snr, ch)
            stats = [v for k in keys for v in (np.mean([r[k] for r in rows]), np.std([r[k] for r in rows]))]
            w.writerow([meth, kb, act, ch, snr, f"{ber:.3e}", len(rows)] + [f"{v:.6g}" for v in stats])
    print(f"wrote {out / 'eval_summary.csv'}")

    # Regression metrics (MSE/RMSE/SNR) over many 1-s test segments, error-free channel
    T = np.load(Path(a.data) / "test.npy", mmap_mode="r")
    idx = np.random.default_rng(0).choice(len(T), min(a.regression_segments, len(T)), replace=False)
    S = from_int16(np.asarray(T[np.sort(idx)]))
    rows = []
    for name, m, _ in ae_models:
        with torch.no_grad():
            st = torch.from_numpy(S).unsqueeze(1)
            Y = torch.cat([m(st[j : j + 32]) for j in range(0, len(S), 32)]).squeeze(1).numpy()
        rows.append((name, m.kbps, Y))
    for kbps, codec in G.get("pca", {}).items():
        rows.append(("PCA", kbps, np.stack([codec.transmit(s, None, "awgn", None) for s in S])))
    with open(out / "test_regression.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "kbps", "n_segments", "mse", "rmse", "snr_db"])
        for name, kb, Y in rows:
            Y = np.clip(Y, -1, 1)
            mse = float(np.mean((S - Y) ** 2))
            w.writerow([name, kb, len(S), f"{mse:.6g}", f"{math.sqrt(mse):.6g}", f"{snr_db(S, Y):.3f}"])
    print(f"wrote {out / 'test_regression.csv'}")


if __name__ == "__main__":
    main()
