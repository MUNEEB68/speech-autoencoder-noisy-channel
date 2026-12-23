"""Learned speech codec over noisy wireless channels (1D-CNN autoencoder + baselines)."""

SR = 16000          # sample rate (Hz)
SEG_LEN = 16000     # 1-second training segments
FRAME = 320         # 20 ms frame = total encoder stride
FRAME_RATE = SR // FRAME  # 50 frames / s
