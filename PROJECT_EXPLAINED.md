# What we built and how it works

Project: *1D-CNN Autoencoder-Based Speech Compression over Noisy Wireless Channels*
(Machine Learning, BEE-15B, Group I).

## The idea in three sentences

MP3 and Opus compress speech well. But if even a few bits flip on a noisy wireless
link, the audio breaks up or goes silent: the "cliff effect". We trained a neural
network to compress speech while the noisy channel sits *inside* the network during
training, so it learns a code that degrades gracefully instead of breaking.

## The whole procedure, step by step

### 1. Data (LibriSpeech)

- **Source:** LibriSpeech, free audiobook speech from openslr.org.
  - Training: `train-clean-100`, 100 h, 251 speakers.
  - Testing: `test-clean`, 40 other speakers.
- **Split by speaker:** 226 speakers for training, 25 for validation, and the
  test-clean speakers for testing. The model is always tested on voices it never
  heard.
- **Preprocessing for every clip:**
  1. Load at 16 kHz mono.
  2. Scale so the loudest sample is 0.95.
  3. Cut off silence at the start and end.
  4. Chop into 1-second pieces (16,000 samples) and drop near-silent pieces.
- **Result:** 296,440 training pieces (about 82 h), 33,051 validation pieces and
  16,692 test pieces.
- **Training crops:** each example is a random 0.5-s crop, with a random volume
  between 50% and 100%.

### 2. The wireless channel (simulated)

Every codec, ours and the baselines, sends **bits**. Each bit becomes a BPSK symbol
(+1 or −1), noise is added, and the receiver guesses the bit from the sign.

- **AWGN:** the signal plus Gaussian noise.
- **Rayleigh fading:** the signal is also scaled by a random fade on every bit,
  like a phone moving around. It is much harsher than AWGN.
- **Channel SNR:** swept from 0 to 20 dB. At 0 dB, AWGN flips 7.9% of bits and
  Rayleigh flips 14.6%.

### 3. The network (what it has inside)

It is an **autoencoder**. The encoder squeezes 20 ms of speech (320 samples) into a
few numbers, those numbers are sent as bits, and the decoder rebuilds the 320
samples.

```
speech -> ENCODER -> QUANTIZER -> bits -> NOISY CHANNEL -> bits -> DECODER -> speech
```

**Encoder** (about 6.6 M parameters)
- `Conv1d(1 -> 512, kernel 640, stride 320)`: a *learned filterbank*. Every 20 ms it
  looks at a 40 ms window and outputs 512 features, so 16,000 samples/s becomes
  50 frames/s.
- 6 residual blocks. Each block is `ELU -> Conv1d(512->512, kernel 3, dilation d) -> ELU -> Conv1d(512->512, kernel 1)`
  plus a skip connection, with dilations 1, 2, 4, 1, 2, 4. This lets every frame
  see its neighbours, about ±280 ms of context.
- `ELU -> Conv1d(512 -> D, kernel 3) -> tanh`: D numbers per frame, each between −1 and 1.

**Quantizer** (no parameters)
- Each of the D numbers is rounded to one of 16 levels, which is 4 bits.
- Bitrate = D × 4 bits × 50 frames/s:

| Bitrate | D (numbers per frame) | Bits per 20 ms frame |
|---|---|---|
| 4 kbps | 20 | 80 |
| 8 kbps | 40 | 160 |
| 16 kbps | 80 | 320 |

- Rounding has no gradient, so we use the *straight-through* trick: in the backward
  pass, rounding is treated as if it did nothing.

**Channel layer** (no parameters, only in training and testing)
- The 4-bit codes become BPSK bits and get flipped exactly as in step 2.
- The decoder receives the *corrupted* values. The gradient flows straight through
  to the encoder.

**Decoder** (about 6.6 M parameters): the mirror image of the encoder.
- `Conv1d(D -> 512, kernel 3)`.
- 6 residual blocks, same as the encoder.
- `ELU -> ConvTranspose1d(512 -> 1, kernel 640, stride 320)`: a learned
  *overlap-add synthesis* filterbank that turns 50 frames/s back into 16,000
  samples/s.
- `tanh`, so the output stays in [−1, 1].

**Total:** about 13.3–13.5 M parameters, depending on bitrate.

### 4. Training

- **Loss** = `1000 × MSE(waveform)` + `multi-resolution STFT loss`.
  - The STFT loss compares spectrograms at FFT sizes 256, 512, 1024 and 2048.
  - MSE makes the waveform match; STFT makes it sound right.
- **Optimizer:** AdamW, learning rate 5e-4 with warm-up and cosine decay, batch 16,
  gradient clipping at 1.0.
- **Three phases** (the model would not train without this):
  1. First 10% of steps: no quantizer, no channel. Learn a good transform.
  2. Up to 25%: quantizer on, perfect channel. Learn to compress.
  3. Rest: quantizer plus a random noisy channel for every example (SNR uniform
     0–20 dB, half AWGN and half Rayleigh). Learn robustness.
- **Four models:** 4, 8 and 16 kbps, plus an 8 kbps model trained without the
  channel. That last one is the control experiment: it proves the channel training
  is what gives the robustness.
- **Hardware:** 6,000 steps (about 130 minutes) per model on a 4-core laptop CPU, with all four trained
  at once. There was no GPU, which is the main limit on quality.

### 5. Baselines (what we compare against)

- **PCA:** take 20 ms frames, keep the top-k principal components, quantize each
  one, and send the bits. This is a "linear autoencoder" and the lower bound to beat.
- **MP3** (libmp3lame) at 8 and 16 kbps. MP3 has no 4 kbps mode for 16 kHz audio.
- **Opus** (libopus, the codec used by WhatsApp, Discord and others) at 4, 8 and
  16 kbps.
- **Same conditions for all:** the same 100 test clips (3 s each), the same channel,
  the same bit errors.

### 6. Metrics

| Metric | What it measures | Range |
|---|---|---|
| **MSE / RMSE** | Waveform error, the regression measure | lower is better |
| **SNR** | Output signal-to-error ratio, in dB | higher is better |
| **PESQ** | Predicted listening quality | about 1 (bad) to 4.6 (excellent) |
| **STOI** | Intelligibility | 0 to 1 |

## Things that went wrong along the way (useful for the viva)

1. **A SoundStream-style network** (convolutions at every sample rate) was too slow
   on CPU. After 50 minutes it still output near-silence. We switched to the
   frame-rate design above, which is about 3× faster per step.
2. **1-bit codes** (just the sign of each latent) would not train. We switched to
   4-bit quantization.
3. **Loss balance:** with MSE weight 100, the STFT loss dominated and the waveform
   never matched. A weight of 1000 fixed it.
4. **Learning rate 1e-3** made training blow up; 5e-4 works.

## Results

See `README.md` (section *Results*) and `report/main.tex` for the final tables and
figures. The headline:

- **Robustness:** on a noisy channel, the autoencoder keeps working while MP3 and
  Opus collapse. At 8 kbps over AWGN at 4 dB, STOI is about 0.75 for the autoencoder,
  0.24 for Opus and 0.05 for MP3.
- **Clean quality:** on a perfect channel, Opus still sounds much better. PESQ is
  about 2.7 for Opus and 1.3 for ours. Our model mostly keeps sound below about
  1 kHz, because it got only 6,000 training steps on a laptop CPU.
- **More data didn't help:** our first run used 20 h (69 speakers); retraining on all
  100 h (251 speakers) gave the same scores within 0.02. The models were still
  improving when we stopped, so the limit is training time (no GPU), not data.
- **Next step:** train much longer on a GPU (`notebooks/colab_train.ipynb`), and
  possibly add an adversarial (GAN) loss as in SoundStream.

## How to run it

```bash
python scripts/prepare_data.py --hours 110 --out data/processed_full
python scripts/train_pca.py --data data/processed_full
python scripts/train_ae.py --data data/processed_full --kbps 8 --max-steps 6000
python scripts/evaluate.py --data data/processed_full
python scripts/make_plots.py && python scripts/demo_audio.py
```
