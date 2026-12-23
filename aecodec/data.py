"""LibriSpeech loading and preprocessing: normalize, trim silence, cut into 1-s segments."""
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from . import SEG_LEN, SR


def speaker_files(root):
    """Map speaker id -> sorted list of FLAC paths (LibriSpeech layout: spk/chapter/utt.flac)."""
    root = Path(root)
    spk = {}
    for f in sorted(root.rglob("*.flac")):
        spk.setdefault(f.relative_to(root).parts[0], []).append(f)
    return spk


def load_clean(path, top_db=30, peak=0.95):
    """Load a 16 kHz mono clip, trim leading/trailing silence, peak-normalize into [-1, 1]."""
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    x, _ = librosa.effects.trim(x, top_db=top_db)
    m = np.abs(x).max() if len(x) else 0.0
    if m > 0:
        x = x / m * peak
    return x.astype(np.float32)


def segment(x, seg=SEG_LEN, min_rms=0.01):
    """Cut into non-overlapping segments; drop the remainder and near-silent segments."""
    n = len(x) // seg
    if n == 0:
        return np.zeros((0, seg), np.float32)
    segs = x[: n * seg].reshape(n, seg)
    rms = np.sqrt((segs ** 2).mean(axis=1))
    return segs[rms > min_rms]


def to_int16(x):
    return np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16)


def from_int16(x):
    return x.astype(np.float32) / 32767.0


class SegmentDataset(torch.utils.data.Dataset):
    """1-s int16 segments stored in one .npy; returns a random crop of `crop` samples."""

    def __init__(self, npy_path, crop=None, train=True):
        self.data = np.load(npy_path, mmap_mode="r")
        self.crop = crop
        self.train = train

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        x = from_int16(np.asarray(self.data[i]))
        if self.crop and self.crop < len(x):
            start = np.random.randint(0, len(x) - self.crop + 1) if self.train else 0
            x = x[start : start + self.crop]
        if self.train:  # light gain augmentation
            x = x * np.random.uniform(0.5, 1.0)
        return torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0)
