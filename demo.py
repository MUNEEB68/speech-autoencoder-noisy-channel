import platform, subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from aecodec import SR
from aecodec.baselines import PCACodec, align, corrupt, ff_decode, ff_encode, find_lag
from aecodec.channel import bit_channel, theoretical_ber
from aecodec.metrics import pesq_wb
from aecodec.model import load_model
from pystoi import stoi


def play(path):
    if platform.system() == "Windows":
        import winsound
        winsound.PlaySound(str(path), winsound.SND_FILENAME)
    else:
        cmd = ["afplay"] if platform.system() == "Darwin" else ["aplay", "-q"]
        subprocess.run(cmd + [str(path)])


ckpt = Path("checkpoints/ae_8k.pt")
if not ckpt.exists():
    print("checkpoints/ae_8k.pt not found: running PCA, MP3 and Opus only")
ae = load_model(ckpt) if ckpt.exists() else None
pca = PCACodec.load("checkpoints/pca.npz", 8.0)
x = sf.read("results/demo/clip0_original.wav", dtype="float32")[0]
out = Path("results/live"); out.mkdir(parents=True, exist_ok=True)
enc = {c: ff_encode(x, c, 8.0) for c in ("mp3", "opus")}
lag = {c: find_lag(x, ff_decode(d, c)) for c, d in enc.items()}

print("\nPlaying ORIGINAL speech (16 kHz)...")
play("results/demo/clip0_original.wav")

for title, ch, snr in [("No channel errors", "clean", None),
                       ("AWGN channel, 4 dB", "awgn", 4.0),
                       ("Rayleigh fading, 10 dB", "rayleigh", 10.0)]:
    ber = 0.0 if snr is None else theoretical_ber(snr, ch)
    print(f"\n=== {title}  (bit error rate {ber:.2%}) ===")
    print(f"{'codec':<16}{'STOI':>6}{'PESQ':>7}")
    rng = np.random.default_rng(0)
    outs = {}
    if ae:
        with torch.no_grad():
            b = ae.encode(torch.from_numpy(x)[None, None])
            if snr is not None:
                b = bit_channel(b, torch.tensor([snr]), torch.tensor([ch == "rayleigh"]),
                                torch.Generator().manual_seed(0))
            outs["Autoencoder"] = ae.decode(b)[0, 0].numpy()
    outs["PCA"] = pca.transmit(x, snr, ch, rng)
    for c, name in (("mp3", "MP3"), ("opus", "Opus")):
        outs[name] = align(ff_decode(corrupt(enc[c], c, snr, ch, rng), c), lag[c], len(x))
    for name, y in outs.items():
        y = np.clip(y, -1, 1)
        path = out / f"{name}_{ch}.wav"
        sf.write(path, y, SR)
        try:
            p = f"{pesq_wb(x, y):.2f}"
        except Exception:
            p = "n/a"
        print(f"{name:<16}{stoi(x, y, SR):>6.2f}{p:>7}", flush=True)
        input("   press Enter to listen...")
        play(path)