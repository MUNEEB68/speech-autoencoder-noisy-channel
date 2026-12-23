"""BPSK over AWGN / Rayleigh fading channels with coherent hard-decision detection.

Every codec in this project (autoencoder, PCA, MP3, Opus) sends *bits*, which are
mapped to BPSK symbols x in {-1,+1} with unit energy and received as

    y = h * x + n,   n ~ N(0, 1 / (2 * SNR)),  SNR = Eb/N0 (linear)
    h = 1                      (AWGN)
    h ~ Rayleigh, E[h^2] = 1   (fast fading, i.i.d. per symbol, ideal interleaving, perfect CSI)

and detected as sign(y).  By symmetry a bit is flipped iff h + n' < 0 for an
independent n' ~ N(0, sigma^2), so only the flip pattern has to be simulated.
"""
import math

import numpy as np
import torch

CHANNELS = ("awgn", "rayleigh")


def theoretical_ber(snr_db, kind):
    if snr_db is None:
        return 0.0
    g = 10 ** (snr_db / 10)
    if kind == "awgn":
        return 0.5 * math.erfc(math.sqrt(g))
    if kind == "rayleigh":
        return 0.5 * (1 - math.sqrt(g / (1 + g)))
    raise ValueError(kind)


# NumPy version, used for the baselines
def flip_mask(n_bits, snr_db, kind, rng):
    """Boolean mask of flipped bits for `n_bits` BPSK symbols. snr_db=None -> error-free."""
    if snr_db is None:
        return np.zeros(n_bits, bool)
    sigma = math.sqrt(1.0 / (2 * 10 ** (snr_db / 10)))
    if kind == "awgn":
        h = 1.0
    else:
        h = np.sqrt((rng.standard_normal(n_bits) ** 2 + rng.standard_normal(n_bits) ** 2) / 2)
    return (h + sigma * rng.standard_normal(n_bits)) < 0


def transmit_bits(bits, snr_db, kind, rng):
    """bits: uint8 array of 0/1 (any shape). Returns received hard-decision bits."""
    flips = flip_mask(bits.size, snr_db, kind, rng).reshape(bits.shape)
    return bits ^ flips.astype(np.uint8)


def transmit_bytes(data, snr_db, kind, rng):
    """Flip bits of a byte string as if every bit were sent over the channel."""
    if snr_db is None or len(data) == 0:
        return bytes(data)
    bits = np.unpackbits(np.frombuffer(data, np.uint8))
    return np.packbits(transmit_bits(bits, snr_db, kind, rng)).tobytes()


# PyTorch version, used inside the autoencoder during training
def bit_channel(b, snr_db, rayleigh, generator=None):
    """Differentiable channel for +-1 symbols.

    b:        (B, C, L) tensor of +-1 values (straight-through binarized latent)
    snr_db:   (B,) tensor of channel SNRs in dB, or None for an error-free channel
    rayleigh: (B,) bool tensor, True -> Rayleigh fading, False -> AWGN
    Returns b with flipped symbols. A flip multiplies by -1, so the gradient passes
    through with the same sign (the flip pattern itself is not differentiated).
    """
    if snr_db is None:
        return b
    B = b.shape[0]
    shape = (B,) + (1,) * (b.dim() - 1)
    g = 10 ** (snr_db.view(shape) / 10)
    sigma = torch.sqrt(1.0 / (2 * g))
    kw = dict(device=b.device, dtype=b.dtype, generator=generator)
    n = torch.randn(b.shape, **kw) * sigma
    hr = torch.sqrt((torch.randn(b.shape, **kw) ** 2 + torch.randn(b.shape, **kw) ** 2) / 2)
    h = torch.where(rayleigh.view(shape), hr, torch.ones_like(hr))
    sign = torch.where(h + n < 0, -1.0, 1.0).to(b.dtype)
    return b * sign.detach()
