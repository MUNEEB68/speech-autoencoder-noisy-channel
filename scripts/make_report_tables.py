"""Generate LaTeX tables and number macros for report/main.tex from the evaluation CSVs.

Writes report/tables/*.tex and report/tables/numbers.tex, and copies the figures to
report/figures/, so the report always shows the latest results.
"""
import csv
import shutil
from pathlib import Path

RES = Path("results")
OUT = Path("report/tables")
FIG = Path("report/figures")


def load():
    rows = list(csv.DictReader(open(RES / "eval_summary.csv")))
    for r in rows:
        r["kbps"] = float(r["kbps"])
    return rows


def get(rows, method, kbps, channel, snr, key):
    for r in rows:
        if r["method"] == method and r["kbps"] == kbps and r["snr_db"] == snr and \
                (snr == "clean" or r["channel"] == channel):
            return float(r[f"{key}_mean"])
    return None


METHODS_8 = [("AE", "AE (channel-trained)"), ("AE (no channel training)", "AE (no channel training)"),
             ("PCA", "PCA"), ("MP3", "MP3"), ("Opus", "Opus")]
# (channel, snr, LaTeX-safe column tag used in macro names)
COLS = [("clean", "clean", "None"), ("awgn", "8.0", "AEight"), ("awgn", "6.0", "ASix"), ("awgn", "4.0", "AFour"),
        ("awgn", "0.0", "AZero"), ("rayleigh", "15.0", "RFifteen"), ("rayleigh", "10.0", "RTen"),
        ("rayleigh", "0.0", "RZero")]


def fmt(v, key):
    if v is None:
        return "--"
    t = f"{v:.2f}" if key != "snr" else f"{v:.1f}"
    return t.replace("-", "$-$")


def table_vs_channel(rows, key, caption, label):
    head = " & ".join(["Method", "No err.", "AWGN 8", "AWGN 6", "AWGN 4", "AWGN 0", "Ray. 15", "Ray. 10", "Ray. 0"])
    lines = [r"\begin{table*}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{l" + "c" * len(COLS) + "}", r"\toprule", head + r" \\", r"\midrule"]
    for m, name in METHODS_8:
        vals = [get(rows, m, 8.0, c, s, key) for c, s, _ in COLS]
        lines.append(" & ".join([name] + [fmt(v, key) for v in vals]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    best = {}
    for j, (c, s, _) in enumerate(COLS):
        vals = [(get(rows, m, 8.0, c, s, key) or -1e9, m) for m, _ in METHODS_8]
        best[j] = max(vals)[1]
    out = list(lines)
    # mark the best entry per column in bold
    body_start = lines.index(r"\midrule") + 1
    for i, (m, name) in enumerate(METHODS_8):
        cells = lines[body_start + i].rstrip(r" \\").split(" & ")
        for j in range(len(COLS)):
            if best[j] == m:
                cells[j + 1] = rf"\textbf{{{cells[j + 1]}}}"
        out[body_start + i] = " & ".join(cells) + r" \\"
    return "\n".join(out) + "\n"


def table_clean_bitrates(rows):
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Quality on an error-free channel (mean of 100 test excerpts).}",
             r"\label{tab:clean}", r"\begin{tabular}{lcccc}", r"\toprule",
             r"Method & kbps & PESQ & STOI & SNR (dB) \\", r"\midrule"]
    for m in ["AE", "PCA", "MP3", "Opus"]:
        for kb in [4.0, 8.0, 16.0]:
            p = get(rows, m, kb, "clean", "clean", "pesq")
            if p is None:
                continue
            lines.append(f"{m} & {kb:g} & {p:.2f} & {get(rows, m, kb, 'clean', 'clean', 'stoi'):.2f} & "
                         f"{get(rows, m, kb, 'clean', 'clean', 'snr'):.1f} \\\\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def table_regression():
    rows = list(csv.DictReader(open(RES / "test_regression.csv")))
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Regression metrics on 2{,}000 one-second test segments, error-free channel.}",
             r"\label{tab:regression}", r"\begin{tabular}{lcccc}", r"\toprule",
             r"Method & kbps & MSE ($\times10^{-3}$) & RMSE & SNR (dB) \\", r"\midrule"]
    for r in rows:
        name = r["method"].replace("AE (no channel training)", "AE, no channel")
        lines.append(f"{name} & {float(r['kbps']):g} & {float(r['mse']) * 1e3:.2f} & {float(r['rmse']):.4f} & "
                     f"{float(r['snr_db']):.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def numbers(rows):
    """\\newcommand macros for numbers quoted in the text."""
    def n(name, v, d=2):
        return rf"\newcommand{{\{name}}}{{{v:.{d}f}}}".replace("{-", "{$-$")
    L = []
    for m, tag in [("AE", "AE"), ("AE (no channel training)", "NC"), ("PCA", "PCA"), ("MP3", "MPthree"), ("Opus", "Opus")]:
        for c, s, ctag in COLS:
            for key, ktag, d in [("stoi", "Stoi", 2), ("pesq", "Pesq", 2), ("snr", "Snr", 1)]:
                v = get(rows, m, 8.0, c, s, key)
                if v is not None:
                    L.append(n(f"{tag}{ktag}{ctag}", v, d))
    for m, tag in [("Opus", "Opus"), ("AE", "AE"), ("MP3", "MPthree"), ("PCA", "PCA")]:
        v = get(rows, m, 16.0, "clean", "clean", "pesq")
        if v is not None:
            L.append(n(f"{tag}PesqSixteenNone", v))
    return "\n".join(L) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rows = load()
    (OUT / "stoi8.tex").write_text(table_vs_channel(
        rows, "stoi", "STOI at 8~kbps versus channel (Eb/N0 in dB). Bold: best per column.", "tab:stoi8"))
    (OUT / "snr8.tex").write_text(table_vs_channel(
        rows, "snr", "Output SNR (dB) at 8~kbps versus channel (Eb/N0 in dB). Bold: best per column.", "tab:snr8"))
    (OUT / "pesq8.tex").write_text(table_vs_channel(
        rows, "pesq", "Wideband PESQ at 8~kbps versus channel (Eb/N0 in dB). Bold: best per column.", "tab:pesq8"))
    (OUT / "clean.tex").write_text(table_clean_bitrates(rows))
    (OUT / "regression.tex").write_text(table_regression())
    (OUT / "numbers.tex").write_text(numbers(rows))
    for f in (RES / "figures").glob("*.png"):
        shutil.copy(f, FIG / f.name)
    print("wrote", sorted(p.name for p in OUT.iterdir()), "and", len(list(FIG.iterdir())), "figures")


if __name__ == "__main__":
    main()
