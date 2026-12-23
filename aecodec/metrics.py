"""Evaluation metrics: MSE, RMSE, SNR, wideband PESQ and STOI."""
import warnings

import numpy as np
from pesq import pesq as _pesq
from pystoi import stoi as _stoi

from . import SR


def snr_db(ref, est):
    err = np.sum((ref - est) ** 2)
    return float(10 * np.log10(np.sum(ref ** 2) / max(err, 1e-12)))


def pesq_wb(ref, est):
    """Wideband PESQ (MOS-LQO, about 1.04-4.64). A failed/garbage signal scores the floor 1.0."""
    try:
        return float(_pesq(SR, ref.astype(np.float32), est.astype(np.float32), "wb"))
    except Exception:
        return 1.0


def stoi(ref, est):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            v = float(_stoi(ref, est, SR, extended=False))
        except Exception:
            v = 0.0
    return 0.0 if not np.isfinite(v) else v


def all_metrics(ref, est):
    est = np.clip(np.nan_to_num(est), -1.0, 1.0)
    mse = float(np.mean((ref - est) ** 2))
    return dict(mse=mse, rmse=float(np.sqrt(mse)), snr=snr_db(ref, est),
                pesq=pesq_wb(ref, est), stoi=stoi(ref, est))
