#!/usr/bin/env python3
"""Turn the bench TSV files into the LaTeX fragments included by paper/paper.tex.

    python -I bench/make_tables.py <results-dir> <out-dir>

Reads <results-dir>/*.tsv (one per suite, written by bench/bench.sh) and writes into <out-dir>:
  tab_main.tex      bits per byte of every compressor on every suite
  tab_adapters.tex  what the per-file adapters add, per suite
  tab_perfile.tex   one row per file (longtable body)
  fig_ratio.tex     pgfplots series: Lorapack size / best baseline size, per file
  numbers.tex       \\newcommand macros for numbers quoted in the text
"""
import csv, glob, os, sys

SUITES = [  # (key, label, kind)
    ("enwik8", "enwik8 test (5 MB)", "in-distribution"),
    ("web", "C4 web text (20 files)", "in-distribution"),
    ("python", "Python (CodeParrot)", "in-distribution"),
    ("canterbury", "Canterbury", "out of distribution"),
    ("calgary", "Calgary", "out of distribution"),
    ("silesia1m", "Silesia (first 1 MiB)", "out of distribution"),
]
BASELINES = ["gzip", "bzip2", "xz", "zstd", "brotli", "zstd_dict_small", "zstd_dict_large"]
HEAD = {"gzip": "gzip", "bzip2": "bzip2", "xz": "xz", "zstd": "zstd", "brotli": "brotli", "zstd_dict_small": "zstd+d",
        "zstd_dict_large": "zstd+D", "lp_base": "LP base", "lp_best": "LP +LoRA"}


def load(d):
    rows = []
    for p in sorted(glob.glob(os.path.join(d, "*.tsv"))):
        with open(p) as f:
            rd = csv.DictReader(f, delimiter="\t")
            if rd.fieldnames and "suite" in rd.fieldnames and "lp_best" in rd.fieldnames:  # skip the overlap tables
                rows += list(rd)
    return rows


def main(rd, out):
    os.makedirs(out, exist_ok=True)
    rows = load(rd)
    by = {k: [r for r in rows if r["suite"] == k] for k, _, _ in SUITES}
    cols = BASELINES + ["lp_base", "lp_best"]
    tot = {k: {c: sum(int(r[c]) for r in rs) for c in cols + ["raw"]} for k, rs in by.items() if rs}
    num = {}

    # --- main table: bits per byte
    with open(os.path.join(out, "tab_main.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}l r " + "r" * len(cols) + "@{}}\n\\toprule\n")
        f.write("Suite & Files & " + " & ".join(HEAD[c] for c in cols) + " \\\\\n\\midrule\n")
        prev = None
        for k, label, kind in SUITES:
            if k not in tot:
                continue
            if prev and kind != prev:
                f.write("\\midrule\n")
            prev = kind
            t = tot[k]
            best = min(t[c] for c in cols)
            cells = []
            for c in cols:
                v = 8.0 * t[c] / t["raw"]
                s = f"{v:.3f}"
                cells.append(f"\\textbf{{{s}}}" if t[c] == best else s)
            f.write(f"{label} & {len(by[k])} & " + " & ".join(cells) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # --- adapter table
    with open(os.path.join(out, "tab_adapters.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\nSuite & Files & Used & Gain & On used \\\\\n\\midrule\n")
        for k, label, _ in SUITES:
            rs = by[k]
            if not rs:
                continue
            used = [r for r in rs if int(r["lp_best"]) < int(r["lp_base"])]
            gb = 100 * (1 - tot[k]["lp_best"] / tot[k]["lp_base"])
            gu = 100 * (1 - sum(int(r["lp_best"]) for r in used) / sum(int(r["lp_base"]) for r in used)) if used else 0.0
            f.write(f"{label} & {len(rs)} & {len(used)} & {gb:.2f}\\% & {gu:.2f}\\% \\\\\n")
            num[f"gain_{k}"] = f"{gb:.2f}"
        f.write("\\bottomrule\n\\end{tabular}\n")

    # --- per-file tables, one tabular per suite
    with open(os.path.join(out, "tab_perfile.tex"), "w") as f:
        for k, label, _ in SUITES:
            rs = by[k]
            if not rs:
                continue
            f.write("\\begin{center}\\textbf{" + label + "}\\\\[2pt]\n\\footnotesize\\setlength{\\tabcolsep}{4pt}\n")
            f.write("\\begin{tabular}{@{}lrrrrrrrl@{}}\n\\toprule\n")
            f.write("File & Raw & gzip & xz & brotli & zstd+D & LP base & LP +LoRA & ok \\\\\n\\midrule\n")
            for r in rs:
                name = r["file"].replace("_", "\\_")
                v = {c: int(r[c]) for c in cols + ["raw"]}
                best = min(v[c] for c in cols)
                cells = [f"{v[c]:,}" if v[c] != best else f"\\textbf{{{v[c]:,}}}" for c in ["gzip", "xz", "brotli", "zstd_dict_large", "lp_base", "lp_best"]]
                f.write(f"\\tool{{{name}}} & {v['raw']:,} & " + " & ".join(cells) + " & " + ("ok" if r["ok"] == "ok" else "FAIL") + " \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n\\end{center}\n")

    # --- text-like vs binary split of the three benchmark corpora (by data type, from the corpora's documentation)
    BINARY = {"kennedy.xls", "ptt5", "sum", "geo", "obj1", "obj2", "pic", "mozilla.1m", "mr.1m", "ooffice.1m", "osdb.1m", "sao.1m",
              "x-ray.1m", "reymont.1m"}
    ood = [r for r in rows if r["suite"] in ("canterbury", "calgary", "silesia1m")]
    with open(os.path.join(out, "tab_split.tex"), "w") as f:
        scols = ["gzip", "bzip2", "xz", "brotli", "zstd_dict_large", "lp_base", "lp_best"]
        f.write("\\begin{tabular}{@{}lrr" + "r" * len(scols) + "@{}}\n\\toprule\n")
        f.write("Files & N & Raw MB & " + " & ".join(HEAD[c] for c in scols) + " \\\\\n\\midrule\n")
        for name, grp in (("Text-like", [r for r in ood if r["file"] not in BINARY]), ("Binary", [r for r in ood if r["file"] in BINARY])):
            t = {c: sum(int(r[c]) for r in grp) for c in scols + ["raw"]}
            best = min(t[c] for c in scols)
            cells = []
            for c in scols:
                v = f"{8.0 * t[c] / t['raw']:.3f}"
                cells.append(f"\\textbf{{{v}}}" if t[c] == best else v)
            f.write(f"{name} & {len(grp)} & {t['raw'] / 1e6:.2f} & " + " & ".join(cells) + " \\\\\n")
            key = name.lower().replace("-", "_")
            num[f"split_{key}_n"] = len(grp)
            num[f"split_{key}_lp_vs_best"] = f"{100 * (t['lp_best'] / min(t[c] for c in scols if c not in ('lp_base', 'lp_best')) - 1):+.1f}"
            num[f"split_{key}_wins"] = sum(1 for r in grp if int(r["lp_best"]) < min(int(r[c]) for c in BASELINES if int(r[c]) > 0))
            num[f"split_{key}_adapter_gain"] = f"{100 * (1 - t['lp_best'] / t['lp_base']):.1f}"
        f.write("\\bottomrule\n\\end{tabular}\n")

    # --- ratio figure: per-file Lorapack / best baseline (log scale), one series per suite
    with open(os.path.join(out, "fig_ratio.tex"), "w") as f:
        for si, (k, label, _) in enumerate(SUITES):
            rs = by[k]
            if not rs:
                continue
            pts = []
            for i, r in enumerate(rs):
                b = min(int(r[c]) for c in BASELINES if int(r[c]) > 0)
                x = si + 1 + (i - (len(rs) - 1) / 2) * (0.7 / max(len(rs) - 1, 1))
                pts.append(f"({x:.3f},{int(r['lp_best']) / b:.4f})")
            f.write(f"\\addplot[only marks, mark=*, mark size=1.1pt, mark options={{fill=black!60}}] coordinates {{{' '.join(pts)}}};\n")

    # --- numbers for the text
    allr = [r for rs in by.values() for r in rs]
    num["files"] = len(allr)
    num["failures"] = sum(r["ok"] != "ok" for r in allr)
    for k in tot:
        t = tot[k]
        num[f"bpb_lp_{k}"] = f"{8 * t['lp_best'] / t['raw']:.3f}"
        num[f"vs_xz_{k}"] = f"{100 * (1 - t['lp_best'] / t['xz']):.1f}"
        num[f"vs_zdl_{k}"] = f"{100 * (1 - t['lp_best'] / t['zstd_dict_large']):.1f}" if t["zstd_dict_large"] else "NA"
        num[f"vs_gzip_{k}"] = f"{100 * (1 - t['lp_best'] / t['gzip']):.1f}"
    with open(os.path.join(out, "numbers.txt"), "w") as f:
        for k, v in sorted(num.items()):
            f.write(f"{k}\t{v}\n")
    print(open(os.path.join(out, "numbers.txt")).read())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
