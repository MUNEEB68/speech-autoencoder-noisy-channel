"""Baselines sent over the same BPSK channel: PCA transform coding, MP3 and Opus (via ffmpeg)."""
import subprocess

import imageio_ffmpeg
import numpy as np

from . import FRAME, FRAME_RATE, SR
from .channel import transmit_bits, transmit_bytes

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


# PCA baseline: keep the top-k principal components of each 20 ms frame
class PCACodec:
    """Keep the top-k principal components of 20 ms frames, quantize each to `bits` bits.

    Coefficient i is clipped to +-clip*std_i and uniformly quantized; indices are sent
    as natural-binary bits (MSB first). Bitrate = k * bits * 50 frames/s.
    """

    def __init__(self, mean, components, std, k, bits, clip=3.0):
        self.mean, self.W, self.k, self.bits = mean, components[:k], k, bits
        self.A = clip * std[:k]
        self.L = 2 ** bits

    @property
    def kbps(self):
        return self.k * self.bits * FRAME_RATE / 1000

    def encode(self, x):
        n = len(x) // FRAME
        frames = x[: n * FRAME].reshape(n, FRAME)
        c = (frames - self.mean) @ self.W.T
        c = np.clip(c, -self.A, self.A)
        idx = np.round((c + self.A) / (2 * self.A) * (self.L - 1)).astype(np.int64)
        shifts = np.arange(self.bits - 1, -1, -1)
        return ((idx[..., None] >> shifts) & 1).astype(np.uint8)  # (n, k, bits)

    def decode(self, bits):
        weights = 1 << np.arange(self.bits - 1, -1, -1)
        idx = (bits.astype(np.int64) * weights).sum(-1)
        c = idx / (self.L - 1) * 2 * self.A - self.A
        return (c @ self.W + self.mean).reshape(-1).astype(np.float32)

    def transmit(self, x, snr_db, kind, rng):
        y = self.decode(transmit_bits(self.encode(x), snr_db, kind, rng))
        out = np.zeros_like(x)
        out[: len(y)] = y
        return out

    @classmethod
    def load(cls, npz_path, kbps):
        d = np.load(npz_path)
        alloc = {float(r): (int(k), int(b)) for r, k, b in d["alloc"]}
        k, b = alloc[float(kbps)]
        return cls(d["mean"], d["components"], d["std"], k, b)


# MP3 / Opus baselines (encoded and decoded with ffmpeg)
def _run(cmd, data):
    p = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return p.stdout


def ff_encode(x, codec, kbps):
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    inp = [FFMPEG, "-nostdin", "-loglevel", "quiet", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0"]
    if codec == "mp3":
        out = ["-c:a", "libmp3lame", "-b:a", f"{kbps}k", "-write_xing", "0", "-id3v2_version", "0", "-f", "mp3"]
    elif codec == "opus":
        out = ["-c:a", "libopus", "-b:a", f"{kbps}k", "-vbr", "off", "-application", "voip",
               "-frame_duration", "20", "-f", "ogg"]
    else:
        raise ValueError(codec)
    return _run(inp + out + ["pipe:1"], pcm)


def ff_decode(data, codec):
    fmt = "mp3" if codec == "mp3" else "ogg"
    cmd = [FFMPEG, "-nostdin", "-loglevel", "quiet", "-err_detect", "ignore_err", "-f", fmt, "-i", "pipe:0",
           "-f", "s16le", "-ar", str(SR), "-ac", "1", "pipe:1"]
    out = _run(cmd, data)
    return np.frombuffer(out[: len(out) // 2 * 2], "<i2").astype(np.float32) / 32767


# Ogg helpers: flip bits only inside Opus audio packets and recompute the page CRCs,
# so the audio goes through the noisy channel but the packet framing stays intact.
def _crc_table():
    t = np.zeros(256, np.uint32)
    for i in range(256):
        r = i << 24
        for _ in range(8):
            r = ((r << 1) ^ 0x04C11DB7) if r & 0x80000000 else (r << 1)
        t[i] = r & 0xFFFFFFFF
    return [int(v) for v in t]


_CRC = _crc_table()


def _ogg_crc(page):
    crc = 0
    for byte in page:
        crc = ((crc << 8) & 0xFFFFFFFF) ^ _CRC[((crc >> 24) & 0xFF) ^ byte]
    return crc


def _ogg_pages(data):
    pos = 0
    while pos + 27 <= len(data) and data[pos : pos + 4] == b"OggS":
        nseg = data[pos + 26]
        hlen = 27 + nseg
        blen = sum(data[pos + 27 : pos + hlen])
        yield pos, hlen, blen
        pos += hlen + blen


def corrupt(data, codec, snr_db, kind, rng):
    """Send an encoded stream over the channel (hard-decision bit errors)."""
    if snr_db is None:
        return data
    if codec == "mp3":
        return transmit_bytes(data, snr_db, kind, rng)  # raw MP3 frames, every bit exposed
    buf = bytearray(data)
    for i, (pos, hlen, blen) in enumerate(_ogg_pages(data)):
        if i < 2 or blen == 0:  # OpusHead / OpusTags setup headers assumed delivered
            continue
        s, e = pos + hlen, pos + hlen + blen
        buf[s:e] = transmit_bytes(bytes(buf[s:e]), snr_db, kind, rng)
        buf[pos + 22 : pos + 26] = b"\0\0\0\0"
        buf[pos + 22 : pos + 26] = _ogg_crc(buf[pos : e]).to_bytes(4, "little")
    return bytes(buf)


def find_lag(ref, dec, max_lag=4000):
    """Codec delay (samples) via cross-correlation of the clean decode with the input."""
    n = len(ref)
    d = np.zeros(n + max_lag, np.float32)
    d[: min(len(dec), n + max_lag)] = dec[: n + max_lag]
    best, lag = -np.inf, 0
    for L in range(0, max_lag + 1):
        v = float(np.dot(ref, d[L : L + n]))
        if v > best:
            best, lag = v, L
    return lag


def align(dec, lag, n):
    out = np.zeros(n, np.float32)
    seg = dec[lag : lag + n]
    out[: len(seg)] = seg
    return out


def payload_kbps(data, codec, seconds):
    """Actual transmitted bitrate: whole MP3 stream / Opus packet bytes only (no Ogg framing)."""
    if codec == "mp3":
        return len(data) * 8 / seconds / 1000
    return sum(b for i, (_, _, b) in enumerate(_ogg_pages(data)) if i >= 2) * 8 / seconds / 1000
