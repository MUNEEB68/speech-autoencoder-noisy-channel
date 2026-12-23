"""Build the train/val/test arrays from LibriSpeech.

- train-clean-100 is split BY SPEAKER (90% train / 10% val), so validation speakers are unseen.
- A subset of `--hours` hours is taken round-robin over speakers (proposal: 20 h subset first).
- test-clean (unseen speakers): all 1-s segments, plus an evaluation set of N fixed 3-s excerpts.

Outputs (int16) in data/processed/: train.npy, val.npy, test.npy, test_eval.npy, meta.json
"""
import argparse
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aecodec import SR  # noqa: E402
from aecodec.data import load_clean, segment, speaker_files, to_int16  # noqa: E402


def pick_files(spk_files, speakers, budget_s, rng):
    """Round-robin over speakers, adding one shuffled utterance at a time, until the budget is met."""
    queues = {s: rng.sample(spk_files[s], len(spk_files[s])) for s in speakers}
    chosen, total = [], 0.0
    while total < budget_s and any(queues.values()):
        for s in speakers:
            if queues[s] and total < budget_s:
                f = queues[s].pop()
                total += sf.info(str(f)).duration
                chosen.append(f)
    return chosen, total


def _segments(path):
    return to_int16(segment(load_clean(path)))


def build(files, workers):
    with Pool(workers) as p:
        parts = p.map(_segments, files, chunksize=16)
    parts = [x for x in parts if len(x)]
    return np.concatenate(parts) if parts else np.zeros((0, SR), np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/LibriSpeech")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--hours", type=float, default=20.0, help="hours of train-clean-100 to use (train+val)")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--eval-utts", type=int, default=100)
    ap.add_argument("--eval-seconds", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", default="", help="comma-separated speaker ids to skip (e.g. partially downloaded)")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    spk = speaker_files(Path(a.raw) / "train-clean-100")
    skip = set(a.exclude.split(",")) - {""}
    speakers = sorted(s for s in spk if s not in skip)
    rng.shuffle(speakers)
    n_val = max(1, round(len(speakers) * a.val_frac))
    val_spk, train_spk = sorted(speakers[:n_val]), sorted(speakers[n_val:])
    budget = a.hours * 3600
    tr_files, tr_s = pick_files(spk, train_spk, budget * (1 - a.val_frac), rng)
    va_files, va_s = pick_files(spk, val_spk, budget * a.val_frac, rng)
    print(f"speakers: {len(train_spk)} train / {len(val_spk)} val; "
          f"raw audio {tr_s / 3600:.1f} h train / {va_s / 3600:.1f} h val")

    train = build(tr_files, a.workers)
    val = build(va_files, a.workers)
    np.save(out / "train.npy", train)
    np.save(out / "val.npy", val)
    print(f"train segments: {len(train)}  val segments: {len(val)}")

    test_files = sorted((Path(a.raw) / "test-clean").rglob("*.flac"))
    test = build(test_files, a.workers)
    np.save(out / "test.npy", test)

    # fixed evaluation excerpts (PESQ/STOI/codec comparisons)
    n_eval = int(a.eval_seconds * SR)
    cand = rng.sample(test_files, len(test_files))
    ev, ev_ids = [], []
    for f in cand:
        x = load_clean(f)
        if len(x) >= n_eval:
            ev.append(to_int16(x[:n_eval]))
            ev_ids.append(f.stem)
        if len(ev) == a.eval_utts:
            break
    np.save(out / "test_eval.npy", np.stack(ev))
    print(f"test segments: {len(test)}  eval excerpts: {len(ev)} x {a.eval_seconds}s")

    meta = dict(hours_requested=a.hours, train_hours_raw=tr_s / 3600, val_hours_raw=va_s / 3600,
                train_speakers=train_spk, val_speakers=val_spk, n_train=len(train), n_val=len(val),
                n_test=len(test), eval_ids=ev_ids, eval_seconds=a.eval_seconds, seed=a.seed)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
