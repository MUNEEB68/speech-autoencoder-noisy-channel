"""Train the 1D-CNN autoencoder codec end-to-end with the noisy bit channel in the loop.

Three phases (fractions of --max-steps):
  [0, soft_frac)          continuous tanh latent, no channel  -> learn a good transform fast
  [soft_frac, clean_frac) +-1 bits (straight-through), error-free channel -> learn to compress
  [clean_frac, end)       +-1 bits over the noisy channel -> learn robustness
In the last phase each example gets a random channel: SNR ~ U[snr_min, snr_max] dB,
Rayleigh with probability p_rayleigh (else AWGN).

    python scripts/train_ae.py --kbps 8 --max-steps 20000
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aecodec.data import SegmentDataset, from_int16  # noqa: E402
from aecodec.losses import CodecLoss  # noqa: E402
from aecodec.model import SpeechAE  # noqa: E402

VAL_CONDITIONS = [("clean", None, False), ("awgn10", 10.0, False), ("awgn4", 4.0, False), ("ray10", 10.0, True)]


@torch.no_grad()
def validate(model, crit, val, device, batch=32):
    model.eval()
    res = {}
    for name, snr, ray in VAL_CONDITIONS:
        g = torch.Generator(device=device).manual_seed(123)
        losses, num, den = [], 0.0, 0.0
        for i in range(0, len(val), batch):
            x = val[i : i + batch].to(device)
            s = None if snr is None else torch.full((len(x),), snr, device=device)
            r = torch.full((len(x),), ray, dtype=torch.bool, device=device)
            y = model(x, s, r, generator=g)
            losses.append(crit(y, x)[0].item() * len(x))
            num += (x ** 2).sum().item()
            den += ((x - y) ** 2).sum().item()
        res[f"loss_{name}"] = sum(losses) / len(val)
        res[f"snr_{name}"] = 10 * math.log10(num / max(den, 1e-12))
    res["loss_val"] = float(np.mean([res[f"loss_{n}"] for n, _, _ in VAL_CONDITIONS]))
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kbps", type=float, default=8.0)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--arch", default="frame", choices=["frame", "deep"])
    ap.add_argument("--qbits", type=int, default=4, help="quantizer bits per latent value")
    ap.add_argument("--channels", default=None, help="frame: '512'; deep: '16,32,64,128,256'")
    ap.add_argument("--crop", type=int, default=8000, help="training crop length (multiple of 320)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--max-minutes", type=float, default=1e9)
    ap.add_argument("--soft-frac", type=float, default=0.1, help="fraction of steps with a continuous latent")
    ap.add_argument("--clean-frac", type=float, default=0.25,
                    help="fraction of steps with an error-free channel (1.0 = ablation: no channel training)")
    ap.add_argument("--snr-min", type=float, default=0.0)
    ap.add_argument("--snr-max", type=float, default=20.0)
    ap.add_argument("--p-rayleigh", type=float, default=0.5)
    ap.add_argument("--mse-weight", type=float, default=1000.0)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-size", type=int, default=256)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    assert a.crop % 320 == 0

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tag = f"{a.kbps:g}k"
    out = Path(a.out or f"checkpoints/ae_{tag}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    log_path = Path(f"results/train_log_{out.stem}.csv")

    ds = SegmentDataset(Path(a.data) / "train.npy", crop=a.crop, train=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, drop_last=True,
                                     num_workers=a.workers, persistent_workers=a.workers > 0)
    vraw = np.load(Path(a.data) / "val.npy", mmap_mode="r")
    vidx = np.random.RandomState(0).choice(len(vraw), min(a.val_size, len(vraw)), replace=False)
    val = torch.from_numpy(from_int16(np.asarray(vraw[np.sort(vidx)]))).unsqueeze(1)

    channels = a.channels or ("512" if a.arch == "frame" else "16,32,64,128,256")
    model = SpeechAE(a.kbps, tuple(int(c) for c in channels.split(",")), a.arch, a.qbits).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} bitrate={a.kbps} kbps ({model.dims} dims x {a.qbits} bits = {model.bits} bits/frame) params={n_params / 1e6:.2f}M "
          f"train segments={len(ds)}", flush=True)
    crit = CodecLoss(a.mse_weight).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.8, 0.99), weight_decay=1e-5)
    # 500-step linear warm-up, then cosine decay to 5% of the base learning rate
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(s, a.max_steps) / a.max_steps))))

    fields = ["step", "minutes", "lr", "train_loss", "train_mse", "train_stft", "loss_val"] + \
             [f"{k}_{n}" for n, _, _ in VAL_CONDITIONS for k in ("loss", "snr")]
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    step, best, t0 = 0, float("inf"), time.time()
    run = {"loss": [], "mse": [], "stft": []}
    model.train()
    done = False
    while not done:
        for x in dl:
            x = x.to(device)
            B = x.shape[0]
            # Training phases: continuous latent (soft_frac) -> quantized, no channel
            # (clean_frac) -> quantized with a random AWGN/Rayleigh channel per example.
            if step < a.clean_frac * a.max_steps:
                snr, ray = None, None
            else:
                snr = torch.empty(B, device=device).uniform_(a.snr_min, a.snr_max)
                ray = torch.rand(B, device=device) < a.p_rayleigh
            y = model(x, snr, ray, hard=step >= a.soft_frac * a.max_steps)
            loss, parts = crit(y, x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run["loss"].append(loss.item()); run["mse"].append(parts["mse"]); run["stft"].append(parts["stft"])

            minutes = (time.time() - t0) / 60
            done = step >= a.max_steps or minutes >= a.max_minutes
            if step % a.val_every == 0 or done:
                v = validate(model, crit, val, device)
                row = dict(step=step, minutes=round(minutes, 2), lr=sched.get_last_lr()[0],
                           train_loss=np.mean(run["loss"]), train_mse=np.mean(run["mse"]),
                           train_stft=np.mean(run["stft"]), **v)
                run = {k: [] for k in run}
                with open(log_path, "a", newline="") as f:
                    csv.writer(f).writerow([row[k] for k in fields])
                noisy_phase = step >= a.clean_frac * a.max_steps
                score = v["loss_clean"] if a.clean_frac >= 1 else v["loss_val"]  # no-channel ablation
                if score < best and (noisy_phase or a.clean_frac >= 1):
                    best = score
                    torch.save({"model": model.state_dict(), "config": model.config, "step": step, "val": v}, out)
                print(f"step {step:6d} {minutes:6.1f} min | train {row['train_loss']:.3f} | val {v['loss_val']:.3f} "
                      f"| SNR clean {v['snr_clean']:.2f} awgn10 {v['snr_awgn10']:.2f} awgn4 {v['snr_awgn4']:.2f} "
                      f"ray10 {v['snr_ray10']:.2f} dB{' *' if score == best else ''}", flush=True)
            if done:
                break
    if not out.exists():  # stopped during the clean phase: still save something usable
        torch.save({"model": model.state_dict(), "config": model.config, "step": step, "val": v}, out)
    print(f"finished: {step} steps in {(time.time() - t0) / 60:.1f} min, best val loss {best:.3f} -> {out}")


if __name__ == "__main__":
    main()
