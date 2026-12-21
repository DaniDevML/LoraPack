#!/usr/bin/env python3
"""Turn the bench TSV files into the LaTeX fragments included by paper/paper.tex.

    python -I bench/make_tables.py <results-dir> <out-dir>

<results-dir> holds one TSV per suite written by bench/bench.sh, and optionally
  seed1/, seed2/, ...   the same TSVs from repeated adapter searches (SEED=1, 2; BASELINES=none)
  online/               TSVs from bench/bench_online.sh
Writes into <out-dir>:
  tab_main.tex      bits per byte of every compressor on every suite
  tab_adapters.tex  what the per-file adapters add, per suite
  tab_split.tex     the three benchmark corpora split into text-like and binary files (pic == ptt5 counted once)
  tab_perfile.tex   one table per suite, one row per file
  tab_seeds.tex     adapter-search variance over seeds
  tab_online.tex    online adaptation versus transmitted adapters
  fig_ratio.tex     pgfplots points: Lorapack size / best baseline size, per file
  numbers.txt       numbers quoted in the text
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
CORPORA = ("canterbury", "calgary", "silesia1m")
BASELINES = ["gzip", "bzip2", "xz", "zstd", "brotli", "ppmd", "zstd_dict_small", "zstd_dict_large"]
HEAD = {"gzip": "gzip", "bzip2": "bzip2", "xz": "xz", "zstd": "zstd-22", "brotli": "brotli", "ppmd": "PPMd",
        "zstd_dict_small": "zstd+d", "zstd_dict_large": "zstd+D", "lp_base": "LP base", "lp_best": "LP +LoRA"}
# data type of the benchmark-corpus files, from the corpora's documentation (decided after seeing the first results)
BINARY = {"kennedy.xls", "ptt5", "sum", "geo", "obj1", "obj2", "pic", "mozilla.1m", "mr.1m", "ooffice.1m", "osdb.1m",
          "sao.1m", "x-ray.1m", "reymont.1m"}
DUPLICATE = {("calgary", "pic")}  # byte-identical to canterbury/ptt5


def load(d):
    rows = []
    for p in sorted(glob.glob(os.path.join(d, "*.tsv"))):
        with open(p) as f:
            rd = csv.DictReader(f, delimiter="\t")
            if rd.fieldnames and "suite" in rd.fieldnames and "lp_best" in rd.fieldnames:
                rows += list(rd)
    return rows


def pct(a, b):  # a relative to b, in percent
    return 100.0 * (a / b - 1.0)


def main(rd, out):
    os.makedirs(out, exist_ok=True)
    rows = load(rd)
    cols = [c for c in BASELINES if any(int(r[c]) > 0 for r in rows)] + ["lp_base", "lp_best"]
    base_cols = [c for c in cols if c not in ("lp_base", "lp_best")]
    by = {k: [r for r in rows if r["suite"] == k] for k, _, _ in SUITES}
    tot = {k: {c: sum(int(r[c]) for r in rs) for c in cols + ["raw"]} for k, rs in by.items() if rs}
    num = {"files": len(rows), "failures": sum(r["ok"] != "ok" for r in rows)}

    # ---- main table: bits per byte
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
            cells = [(f"\\textbf{{{8.0 * t[c] / t['raw']:.3f}}}" if t[c] == best else f"{8.0 * t[c] / t['raw']:.3f}") for c in cols]
            f.write(f"{label} & {len(by[k])} & " + " & ".join(cells) + " \\\\\n")
            bb = min(t[c] for c in base_cols)
            bname = [c for c in base_cols if t[c] == bb][0]
            num[f"bpb_lp_{k}"] = f"{8 * t['lp_best'] / t['raw']:.3f}"
            num[f"vs_best_{k}"] = f"{pct(t['lp_best'], bb):+.1f}"
            num[f"best_name_{k}"] = HEAD[bname]
            for c in base_cols:
                num[f"vs_{c}_{k}"] = f"{pct(t['lp_best'], t[c]):+.1f}"
        f.write("\\bottomrule\n\\end{tabular}\n")

    # ---- adapters table (gain relative to the base model alone, capped at raw storage)
    with open(os.path.join(out, "tab_adapters.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\nSuite & Files & Used & Gain & On used \\\\\n\\midrule\n")
        for k, label, _ in SUITES:
            rs = by[k]
            if not rs:
                continue
            used = [r for r in rs if int(r["lp_best"]) < int(r["lp_base"])]
            gb = -pct(tot[k]["lp_best"], tot[k]["lp_base"])
            gb = 0.0 if abs(gb) < 0.005 else gb
            gu = -pct(sum(int(r["lp_best"]) for r in used), sum(int(r["lp_base"]) for r in used)) if used else 0.0
            f.write(f"{label} & {len(rs)} & {len(used)} & {gb:.2f}\\% & {gu:.2f}\\% \\\\\n")
            num[f"gain_{k}"] = f"{gb:.2f}"
            num[f"used_{k}"] = len(used)
        f.write("\\bottomrule\n\\end{tabular}\n")

    # ---- text-like versus binary (unique files only)
    ood = [r for r in rows if r["suite"] in CORPORA and (r["suite"], r["file"]) not in DUPLICATE]
    groups = (("Text-like", [r for r in ood if r["file"] not in BINARY]), ("Binary", [r for r in ood if r["file"] in BINARY]))
    with open(os.path.join(out, "tab_split.tex"), "w") as f:
        scols = [c for c in cols if c != "zstd_dict_small"]
        f.write("\\begin{tabular}{@{}lrr" + "r" * len(scols) + "@{}}\n\\toprule\n")
        f.write("Files & N & MB & " + " & ".join(HEAD[c] for c in scols) + " \\\\\n\\midrule\n")
        for name, grp in groups:
            if not grp:
                continue
            t = {c: sum(int(r[c]) for r in grp) for c in cols + ["raw"]}
            best = min(t[c] for c in scols)
            cells = [(f"\\textbf{{{8.0 * t[c] / t['raw']:.3f}}}" if t[c] == best else f"{8.0 * t[c] / t['raw']:.3f}") for c in scols]
            f.write(f"{name} & {len(grp)} & {t['raw'] / 1e6:.2f} & " + " & ".join(cells) + " \\\\\n")
            key = name.lower().replace("-", "_")
            bb = min(t[c] for c in base_cols)
            num[f"split_{key}_n"] = len(grp)
            num[f"split_{key}_raw"] = t["raw"]
            num[f"split_{key}_lp_vs_best"] = f"{pct(t['lp_best'], bb):+.1f}"
            num[f"split_{key}_best_name"] = HEAD[[c for c in base_cols if t[c] == bb][0]]
            num[f"split_{key}_lp_vs_xz"] = f"{pct(t['lp_best'], t['xz']):+.1f}"
            num[f"split_{key}_wins"] = sum(1 for r in grp if int(r["lp_best"]) < min(int(r[c]) for c in base_cols if int(r[c]) > 0))
            num[f"split_{key}_adapter_gain"] = f"{-pct(t['lp_best'], t['lp_base']):.1f}"
            num[f"split_{key}_base_vs_raw"] = f"{pct(t['lp_base'], t['raw']):+.1f}"
            num[f"split_{key}_base_unc_vs_raw"] = f"{pct(sum(int(r['lp_base_uncapped']) for r in grp), t['raw']):+.1f}"
        f.write("\\bottomrule\n\\end{tabular}\n")

    # ---- per-file tables
    with open(os.path.join(out, "tab_perfile.tex"), "w") as f:
        for k, label, _ in SUITES:
            rs = by[k]
            if not rs:
                continue
            f.write("\\begin{center}\\textbf{" + label + "}\\\\[2pt]\n\\footnotesize\\setlength{\\tabcolsep}{4pt}\n")
            f.write("\\begin{tabular}{@{}lrrrrrrrrl@{}}\n\\toprule\n")
            f.write("File & Raw & gzip & xz & brotli & PPMd & zstd+D & LP base & LP +LoRA & ok \\\\\n\\midrule\n")
            for r in rs:
                v = {c: int(r[c]) for c in cols + ["raw"]}
                best = min(v[c] for c in cols)
                cells = [(f"{v[c]:,}" if v[c] != best else f"\\textbf{{{v[c]:,}}}") for c in ["gzip", "xz", "brotli", "ppmd", "zstd_dict_large", "lp_base", "lp_best"]]
                name = r["file"].replace("_", "\\_")
                f.write(f"\\tool{{{name}}} & {v['raw']:,} & " + " & ".join(cells) + " & " + ("ok" if r["ok"] == "ok" else "FAIL") + " \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n\\end{center}\n")

    # ---- ratio figure
    with open(os.path.join(out, "fig_ratio.tex"), "w") as f:
        for si, (k, label, _) in enumerate(SUITES):
            rs = by[k]
            if not rs:
                continue
            pts = []
            for i, r in enumerate(rs):
                b = min(int(r[c]) for c in base_cols if int(r[c]) > 0)
                x = si + 1 + (i - (len(rs) - 1) / 2) * (0.7 / max(len(rs) - 1, 1))
                pts.append(f"({x:.3f},{int(r['lp_best']) / b:.4f})")
            f.write(f"\\addplot[only marks, mark=*, mark size=1.1pt, mark options={{fill=black!60}}] coordinates {{{' '.join(pts)}}};\n")

    # ---- published PAQ-family / cmix figures next to our measured per-file totals (Calgary: 14 files, Canterbury: 11)
    PUB = [  # (label, calgary, canterbury, source tag)
        ("cmix, sum of per-file sizes", 546128, 291395, "a"),
        ("cmix, \\tool{calgary.tar}", 534512, None, "a"),
        ("paq8l -8, \\tool{calgary.tar}", 594796, None, "b"),
        ("ppmd -m256 -o10 -r1, \\tool{calgary.tar}", 756106, None, "b"),
        ("bzip2 -9, \\tool{calgary.tar}", 860097, None, "b"),
    ]
    with open(os.path.join(out, "tab_published.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}lrr@{}}\n\\toprule\nCompressor (per file, measured here) & Calgary & Canterbury \\\\\n\\midrule\n")
        for c in ("lp_best", "lp_base", "ppmd", "xz", "brotli", "bzip2", "gzip"):
            v = {k: sum(int(r[c]) for r in by[k]) for k in ("calgary", "canterbury") if by[k]}
            if len(v) == 2:
                f.write(f"{HEAD[c] if c != 'lp_best' else 'Lorapack +LoRA'}{' (7-Zip)' if c == 'ppmd' else ''} & {v['calgary']:,} & {v['canterbury']:,} \\\\\n")
        f.write("\\midrule\nPublished, not run here & & \\\\\n")
        for label, a, b, src in PUB:
            f.write(f"{label}$^{{{src}}}$ & {a:,} & {'---' if b is None else format(b, ',')} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # ---- seeds
    seeds = {0: {(r["suite"], r["file"]): int(r["lp_best"]) for r in rows}}
    for d in sorted(glob.glob(os.path.join(rd, "seed*"))):
        sd = int(os.path.basename(d)[4:])
        seeds[sd] = {(r["suite"], r["file"]): int(r["lp_best"]) for r in load(d)}
    if len(seeds) > 1:
        keys = [k for k in seeds[0] if all(k in seeds[s] for s in seeds)]
        with open(os.path.join(out, "tab_seeds.tex"), "w") as f:
            f.write("\\begin{tabular}{@{}lr" + "r" * len(seeds) + "rr@{}}\n\\toprule\n")
            f.write("Files & N & " + " & ".join(f"seed {s}" for s in seeds) + " & spread & max file \\\\\n\\midrule\n")
            sel = (("enwik8", lambda k: k[0] == "enwik8"),
                   ("Text-like corpus", lambda k: k[0] in CORPORA and k[1] not in BINARY and k not in DUPLICATE),
                   ("Binary corpus", lambda k: k[0] in CORPORA and k[1] in BINARY and k not in DUPLICATE))
            for name, fn in sel:
                ks = [k for k in keys if fn(k)]
                if not ks:
                    continue
                tots = [sum(seeds[s][k] for k in ks) for s in seeds]
                spread = 100.0 * (max(tots) - min(tots)) / (sum(tots) / len(tots))
                fmax = max(100.0 * (max(seeds[s][k] for s in seeds) - min(seeds[s][k] for s in seeds)) / (sum(seeds[s][k] for s in seeds) / len(seeds)) for k in ks)
                f.write(f"{name} & {len(ks)} & " + " & ".join(f"{t:,}" for t in tots) + f" & {spread:.2f}\\% & {fmax:.2f}\\% \\\\\n")
                num[f"seed_n_{name.split()[0].lower()}"] = len(ks)
                num[f"seed_spread_{name.split()[0].lower()}"] = f"{spread:.2f}"
                num[f"seed_maxfile_{name.split()[0].lower()}"] = f"{fmax:.2f}"
            f.write("\\bottomrule\n\\end{tabular}\n")
        num["seeds"] = len(seeds)

    # ---- online adaptation
    orows = []
    for p in sorted(glob.glob(os.path.join(rd, "online", "*.tsv"))):
        with open(p) as fh:
            orows += list(csv.DictReader(fh, delimiter="\t"))
    if orows:
        main_by = {(r["suite"], r["file"]): r for r in rows}
        ncfg = len([c for c in orows[0] if c.startswith("online_")])
        with open(os.path.join(out, "tab_online.tex"), "w") as f:
            f.write("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n")
            f.write("Files & N & base only & transmitted & online (fixed) & online (best of " + str(ncfg) + ")$^{*}$ & online used \\\\\n\\midrule\n")
            for name, grp in (("Text-like", [r for r in orows if r["file"] not in BINARY]), ("Binary", [r for r in orows if r["file"] in BINARY])):
                grp = [r for r in grp if (r["suite"], r["file"]) in main_by and (r["suite"], r["file"]) not in DUPLICATE]
                if not grp:
                    continue
                base = sum(int(main_by[(r["suite"], r["file"])]["lp_base"]) for r in grp)
                trans = sum(int(main_by[(r["suite"], r["file"])]["lp_best"]) for r in grp)
                fixed = sum(min(int(r["online_1"]), int(main_by[(r["suite"], r["file"])]["lp_base"])) for r in grp)
                bestg = sum(min(min(int(r[f"online_{i}"]) for i in range(1, ncfg + 1)), int(main_by[(r["suite"], r["file"])]["lp_base"])) for r in grp)
                used = sum(1 for r in grp if int(r["online_1"]) < int(main_by[(r["suite"], r["file"])]["lp_base"]))
                f.write(f"{name} & {len(grp)} & {base:,} & {trans:,} & {fixed:,} & {bestg:,} & {used} \\\\\n")
                key = name.lower().replace("-", "_")
                num[f"online_{key}_n"] = len(grp)
                num[f"online_{key}_fixed_gain"] = f"{-pct(fixed, base):.1f}"
                num[f"online_{key}_grid_gain"] = f"{-pct(bestg, base):.1f}"
                num[f"online_{key}_trans_gain"] = f"{-pct(trans, base):.1f}"
                num[f"online_{key}_fixed_vs_trans"] = f"{pct(fixed, trans):+.1f}"
                num[f"online_{key}_grid_vs_trans"] = f"{pct(bestg, trans):+.1f}"
                num[f"online_{key}_used"] = used
            f.write("\\bottomrule\n\\end{tabular}\n")
        num["online_files"] = len(orows)
        num["online_total_n"] = len([r for r in orows if (r["suite"], r["file"]) not in DUPLICATE])
        num["online_failures"] = sum(r["ok"] != "ok" for r in orows)

    with open(os.path.join(out, "numbers.txt"), "w") as f:
        for k, v in sorted(num.items()):
            f.write(f"{k}\t{v}\n")
    print(open(os.path.join(out, "numbers.txt")).read())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
