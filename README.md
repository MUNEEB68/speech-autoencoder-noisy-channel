# 1D-CNN Autoencoder-Based Speech Compression over Noisy Wireless Channels

Machine Learning project, BEE-15B, Group I. A learned speech codec (a 1D-CNN autoencoder)
is trained end to end with a simulated noisy wireless channel inside the model. It is
compared with PCA, MP3 and Opus at the same bitrates, over the same channel.

## Contents

| Path | What it is |
|---|---|
| `aecodec/data.py` | LibriSpeech loading: 16 kHz mono, trims silence, normalizes to [−1, 1], cuts 1-s segments |
| `aecodec/channel.py` | BPSK over AWGN or Rayleigh fading with hard-decision detection (NumPy for baselines, differentiable PyTorch for training) |
| `aecodec/model.py` | The autoencoder: encoder → tanh latent → 4-bit quantizer → bits → channel → decoder |
| `aecodec/losses.py` | Training loss: waveform MSE + multi-resolution STFT loss |
| `aecodec/baselines.py` | PCA transform codec; MP3 (libmp3lame) and Opus (libopus) via ffmpeg, with bit errors injected into the bitstream |
| `aecodec/metrics.py` | MSE, RMSE, SNR, wideband PESQ, STOI |
| `scripts/prepare_data.py` | Builds `data/processed/*.npy` (speaker-disjoint train/val split, test-clean for test) |
| `scripts/train_pca.py` | Fits PCA on 20 ms frames and picks the best (components × bits) split for each bitrate |
| `scripts/train_ae.py` | Trains the autoencoder with the channel in the loop |
| `scripts/evaluate.py` | Runs every codec × bitrate × channel × SNR → `results/eval_summary.csv` |
| `scripts/make_plots.py` | Writes figures to `results/figures/` |
| `scripts/demo_audio.py` | Writes before/after WAV files to `results/demo/` |
| `notebooks/colab_train.ipynb` | The same pipeline at full scale on a Colab T4 GPU |

## How to run

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # pesq needs a C compiler
# LibriSpeech -> data/raw/LibriSpeech/{train-clean-100,test-clean}
mkdir -p data/raw && cd data/raw
curl -L https://www.openslr.org/resources/12/train-clean-100.tar.gz | tar -xz
curl -L https://www.openslr.org/resources/12/test-clean.tar.gz | tar -xz
cd ../..
.venv/bin/python scripts/prepare_data.py --hours 110 --out data/processed_full   # all 251 speakers
.venv/bin/python scripts/train_pca.py --data data/processed_full
for k in 4 8 16; do .venv/bin/python scripts/train_ae.py --data data/processed_full --kbps $k --max-steps 6000; done
.venv/bin/python scripts/train_ae.py --data data/processed_full --kbps 8 --clean-frac 1.0 --max-steps 6000 --out checkpoints/ae_8k_nochan.pt  # ablation
.venv/bin/python scripts/evaluate.py --data data/processed_full --ae checkpoints/ae_4k.pt,checkpoints/ae_8k.pt,checkpoints/ae_16k.pt,checkpoints/ae_8k_nochan.pt
.venv/bin/python scripts/make_plots.py
.venv/bin/python scripts/demo_audio.py
```

## Method

**Data.** LibriSpeech train-clean-100 (all 100 h, 251 speakers)
is split by speaker: 226 speakers (90.6 h) for training and 25 (10 h) for validation, so the validation speakers are
unseen. Testing uses test-clean, whose speakers are also unseen. Each clip is
peak-normalized, trimmed of leading and trailing silence (30 dB), and cut into 1-s
segments; near-silent segments are dropped. PESQ, STOI and the codec comparisons
use 100 fixed 3-s excerpts from test-clean.

**Channel.** Every codec sends bits. The bits are BPSK-modulated and received as
`y = h·x + n` at channel SNR Eb/N0 ∈ {0, 2, …, 20} dB, then detected by sign (hard
decisions). For AWGN, h = 1. For Rayleigh fading, h is fast fading, i.i.d. per
symbol, with ideal interleaving and perfect channel knowledge. Bit error rates
follow theory: AWGN 7.9% at 0 dB, Rayleigh 14.6% at 0 dB and 2.3% at 10 dB
(`results/figures/ber_vs_snr.png`).

**Proposed codec (1D-CNN autoencoder).**
- Encoder: a learned analysis filterbank (Conv1d, kernel 640 = 40 ms, stride 320 = 20 ms),
  then 6 residual dilated 1D-conv blocks (512 channels), then a projection to
  `dims` latent channels, then tanh.
- Quantizer: each latent value is uniformly quantized to 4 bits (16 levels) with a
  straight-through gradient. Bitrate = dims × 4 bits × 50 frames/s, so 4, 8 and
  16 kbps use 20, 40 and 80 latent values per 20 ms frame.
- Channel in the loop: the quantized indices become BPSK bits and pass through the
  differentiable channel. The decoder sees the corrupted values, and the gradient
  passes straight through to the encoder.
- Decoder: mirrors the encoder and ends in a learned overlap-add synthesis
  filterbank (ConvTranspose1d, kernel 640, stride 320). About 13.4 M parameters.
- Loss: 1000·MSE + multi-resolution STFT loss (spectral convergence + log magnitude,
  FFT sizes 256 to 2048).
- Training schedule, in three phases:
  1. First 10% of steps: continuous latent, no quantizer.
  2. Up to 25%: quantized, error-free channel.
  3. Remainder: random channel per example. SNR is uniform in 0–20 dB; the channel is
     Rayleigh with probability 0.5, otherwise AWGN.
- Optimizer: AdamW at 5e-4 with warm-up and cosine decay; batch of 16 random 0.5-s crops.
- Ablation: the same 8 kbps model trained without the channel (`--clean-frac 1.0`).
  This isolates the effect of channel-aware training.

**Baselines (same test excerpts, same channel, same SNRs).**
- *PCA:* top-k principal components of 20 ms frames, each uniformly quantized to b
  bits (clipped at ±3σ). The split k × b per bitrate is picked on validation data:
  26×3 at 4 kbps, 40×4 at 8 kbps, 80×4 at 16 kbps.
- *MP3:* libmp3lame CBR at 8 and 16 kbps. MP3 has no 4 kbps mode at 16 kHz. Every
  bit of the MP3 stream goes through the channel.
- *Opus:* libopus CBR, VoIP mode, 20 ms frames, at 4, 8 and 16 kbps. Bit errors hit
  the Opus packets. Packet framing (Ogg pages, re-sealed with valid CRCs) and the
  setup headers are assumed delivered, which favors Opus.
- Codec delay is removed by cross-correlation with the error-free decode.

## Results

All numbers come from `results/eval_summary.csv`: means over 100 unseen-speaker
excerpts of 3 s each. Each model trained for 6,000 steps (about 130 min) on a 4-core laptop CPU
with no GPU, with all four models trained in parallel. An earlier run on a 20 h,
69-speaker subset (archived in `results/v1_20h_69spk/`) gave the same scores
within 0.02, so more data did not help; the step budget is the limit.

### Quality vs channel SNR at 8 kbps

![quality vs SNR](results/figures/quality_vs_snr_8kbps.png)

STOI (intelligibility, 0–1) at 8 kbps:

| Method | Error-free | AWGN 8 dB | AWGN 6 dB | AWGN 4 dB | AWGN 0 dB | Rayleigh 15 dB | Rayleigh 10 dB | Rayleigh 0 dB |
|---|---|---|---|---|---|---|---|---|
| **AE (channel-trained)** | 0.76 | 0.76 | 0.76 | **0.75** | **0.69** | **0.75** | **0.73** | **0.63** |
| AE (no channel training) | 0.80 | 0.79 | **0.77** | 0.71 | 0.56 | 0.73 | 0.67 | 0.48 |
| PCA | 0.69 | 0.68 | 0.65 | 0.58 | 0.44 | 0.61 | 0.54 | 0.38 |
| MP3 | 0.86 | 0.71 | 0.23 | 0.05 | 0.00 | 0.08 | 0.03 | 0.00 |
| Opus | **0.95** | **0.90** | 0.55 | 0.24 | 0.11 | 0.34 | 0.17 | 0.08 |

Output SNR (dB) at 8 kbps:

| Method | Error-free | AWGN 6 dB | AWGN 4 dB | AWGN 0 dB | Rayleigh 10 dB | Rayleigh 0 dB |
|---|---|---|---|---|---|---|
| **AE (channel-trained)** | 6.48 | 6.38 | **5.94** | **3.83** | **5.51** | **2.27** |
| AE (no channel training) | 7.61 | **7.01** | 5.18 | 0.20 | 3.82 | −2.05 |
| PCA | 5.40 | 4.92 | 3.40 | −0.91 | 2.27 | −2.85 |
| MP3 | **10.48** | −1.98 | −2.88 | −0.41 | −2.71 | 0.00 |
| Opus | 6.11 | −3.90 | −7.09 | −8.90 | −8.05 | −8.27 |

Wideband PESQ at 8 kbps: error-free, Opus 2.66, MP3 1.50, PCA 1.32, AE 1.29. Once bit
errors are heavy (AWGN ≤ 4 dB or Rayleigh ≤ 10 dB), every method is at 1.0–1.3 and the
AE is about the best of them. Other bitrates are in
`results/figures/quality_vs_snr_4kbps.png`, `results/figures/quality_vs_snr_16kbps.png` and
`results/figures/pesq_vs_bitrate.png`.

Regression metrics over 2,000 one-second test segments, error-free channel
(`results/test_regression.csv`):

| Method | kbps | MSE | RMSE | SNR (dB) |
|---|---|---|---|---|
| AE | 4 | 0.00511 | 0.0715 | 4.08 |
| PCA | 4 | 0.00554 | 0.0744 | 3.73 |
| AE | 8 | 0.00302 | 0.0550 | 6.36 |
| PCA | 8 | 0.00376 | 0.0613 | 5.42 |
| AE | 16 | 0.00235 | 0.0485 | 7.45 |
| PCA | 16 | 0.00304 | 0.0551 | 6.34 |

### Findings

1. **Gradual degradation instead of a cliff (objective 4: met).** MP3 and Opus are
   near-perfect until the bit error rate passes about 10⁻³, then collapse. At 8 kbps
   over AWGN, Opus STOI falls from 0.90 at 8 dB to 0.24 at 4 dB, and MP3 falls from
   0.71 to 0.05. Over the same range the channel-trained AE goes from 0.76 to 0.75,
   and is still 0.69 at 0 dB, where 7.9% of bits are flipped. On Rayleigh fading the
   standard codecs are already broken at 15–20 dB, while the AE stays at 0.63–0.76
   STOI over the whole range.
2. **Training with the channel in the loop is what buys the robustness.** The
   ablation model, with the same architecture and bitrate but trained only on an
   error-free channel, is slightly better when there are no errors (7.6 vs 6.5 dB
   SNR). It degrades much faster, though: −2.1 vs +2.3 dB SNR, and 0.48 vs 0.63
   STOI, on Rayleigh at 0 dB. The channel-trained codec trades a little clean-channel
   quality for robustness, as joint source-channel coding predicts.
3. **The AE beats the linear PCA baseline at every bitrate and channel condition**
   in SNR, MSE and STOI. The gap widens as the channel gets worse: at 8 kbps, AWGN
   0 dB, STOI is 0.69 vs 0.44. (PESQ is the exception: on an error-free channel PCA
   scores slightly higher, 1.32 vs 1.29 at 8 kbps.)
4. **On an error-free channel, Opus is still far better perceptually (target not
   met).** The proposal aimed for PESQ > 3.0 at 8 kbps; the AE reaches 1.29. With
   only 6,000 CPU training steps, the AE reproduces mostly the strong
   low-frequency content below about 1 kHz and loses the high bands
   (`results/figures/spectrograms_8kbps.png`). That limits PESQ, while STOI and SNR
   are fine. Published neural codecs that beat Opus train for hundreds of thousands
   of GPU steps, often with adversarial losses. Going from 20 h to 100 h of training data changed
   nothing, and every model's best checkpoint was its last step, so the models
   were still improving: compute, not data, is the bottleneck. The Colab notebook runs a 768-channel
   model for 40,000 steps on a T4, the obvious next step. It has not been run yet.

### Demo audio

`results/demo/` has 3 test clips × {original, AE, PCA, MP3, Opus} at 8 kbps ×
{no errors, AWGN 8 dB, AWGN 4 dB, Rayleigh 10 dB}. For example, compare
`clip0_AE_8k_awgn4dB.wav` with `clip0_Opus_8k_awgn4dB.wav` and `clip0_MP3_8k_awgn4dB.wav`.

### Notes and limitations

- MP3 has no 4 kbps mode at 16 kHz, so MP3 appears only at 8 and 16 kbps. Opus at
  4 kbps is below its useful range.
- The Opus comparison favors Opus: packet framing and headers are assumed error-free.
  No baseline uses channel coding (FEC) or interleaving, and neither does the AE.
  Adding FEC to the standard codecs would move their cliff to a lower SNR at the cost
  of bitrate.
- PESQ is not monotonic for MP3 and Opus at very low SNR. Their output is mostly
  silence or bursts there, and PESQ near its 1.0 floor is not meaningful; STOI and
  SNR are more informative in that regime.
- Model design history: a first SoundStream-style model (`--arch deep`, convolutions
  at every resolution) and a 1-bit sign latent both failed to converge within the CPU
  budget; the logs are in `results/old_deep/`. The frame-rate filterbank model with a
  4-bit quantizer, staged training and MSE weight 1000 is what's reported above.
