#!/usr/bin/env python3
"""Turn the bench TSV files into the LaTeX fragments included by paper/paper.tex.

    python -I bench/make_tables.py <results-dir> <out-dir> [model bytes, default: the MLP base model file]

<results-dir> holds one TSV per suite written by bench/bench.sh, and optionally
  seed1/, seed2/, ...   the same TSVs from repeated adapter searches (SEED=1, 2; BASELINES=none; bench/seed_study.py)
  online_seed1/, ...    online adaptation with further initial adapters (bench/seed_study.py)
  online/               TSVs from bench/bench_online.sh
Writes into <out-dir>:
  tab_main.tex      bits per byte of every compressor on every suite
  tab_adapters.tex  what the per-file adapters add, per suite
  tab_split.tex     the three benchmark corpora split into text-like and binary files (pic == ptt5 counted once)
  tab_perfile.tex   one table per suite, one row per file
  tab_seeds.tex     adapter-search variance over seeds
  tab_online.tex    online adaptation versus transmitted adapters
  tab_fair.tex      Lorapack against the strongest baseline of each suite and of each file, with bootstrap intervals
  tab_size.tex      output with the shared model charged, and the data volume that repays it
  fig_ratio.tex     pgfplots points: Lorapack size / best baseline size, per file
  numbers.txt       numbers quoted in the text
"""
import csv, glob, math, os, random, sys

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


MODEL_BYTES = 5_272_176      # the released base model file (f32 weights and a 16-byte header)
BOOT = 10_000                # bootstrap resamples over files


def per_file_best(r, base_cols):
    """The smallest of the eight baselines on this file, plus one byte to say which one it was."""
    return min(int(r[c]) for c in base_cols if int(r[c]) > 0) + 1


def interval(pairs):
    """95 % percentile bootstrap over files of sum(ours)/sum(reference) - 1, in percent (fixed seed)."""
    rng = random.Random(20261223)
    n = len(pairs)
    stats = []
    for _ in range(BOOT):
        a = b = 0
        for _ in range(n):
            x, y = pairs[rng.randrange(n)]
            a += x
            b += y
        stats.append(100.0 * (a / b - 1.0))
    stats.sort()
    return stats[int(0.025 * BOOT)], stats[int(0.975 * BOOT) - 1]


def signed(x):
    return f"$-${abs(x):.1f}" if x < -0.05 else (f"$+${x:.1f}" if x > 0.05 else "0.0")


def fair_tables(out, rows, base_cols, num):
    distinct = [r for r in rows if (r["suite"], r["file"]) not in DUPLICATE]
    ood = [r for r in distinct if r["suite"] in CORPORA]
    sets = [(k, label, [r for r in rows if r["suite"] == k]) for k, label, _ in SUITES]
    sets += [("text", "Text-like corpus files", [r for r in ood if r["file"] not in BINARY]),
             ("binary", "Binary corpus files", [r for r in ood if r["file"] in BINARY]),
             ("all", "All distinct files", distinct)]
    with open(os.path.join(out, "tab_fair.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n")
        f.write(" & & \\multicolumn{1}{c}{vs.\\ one baseline} & \\multicolumn{3}{c}{vs.\\ best baseline of each file} & \\\\\n")
        f.write("Files & N & total, \\% & total, \\% & 95\\% interval, \\% & geom.\\ mean, \\% & smallest on \\\\\n\\midrule\n")
        for key, label, rs in sets:
            if not rs:
                continue
            lp = sum(int(r["lp_best"]) for r in rs)
            one = min((sum(int(r[c]) for r in rs), c) for c in base_cols)
            each = [per_file_best(r, base_cols) for r in rs]
            pairs = [(int(r["lp_best"]), e) for r, e in zip(rs, each)]
            lo, hi = interval(pairs)
            geo = 100.0 * (math.exp(sum(math.log(a / b) for a, b in pairs) / len(pairs)) - 1.0)
            wins = sum(int(r["lp_best"]) < min(int(r[c]) for c in base_cols if int(r[c]) > 0) for r in rs)
            loo = [100.0 * ((lp - a) / (sum(each) - b) - 1.0) for a, b in pairs]
            if key == "text":
                f.write("\\midrule\n")
            f.write(f"{label} & {len(rs)} & {signed(pct(lp, one[0]))} & {signed(pct(lp, sum(each)))} & [{signed(lo)}, {signed(hi)}] & "
                    f"{signed(geo)} & {wins} of {len(rs)} \\\\\n")
            num[f"fair_{key}_one"] = f"{pct(lp, one[0]):+.1f}"
            num[f"fair_{key}_each"] = f"{pct(lp, sum(each)):+.1f}"
            num[f"fair_{key}_ci"] = f"{lo:+.1f} {hi:+.1f}"
            num[f"fair_{key}_geo"] = f"{geo:+.1f}"
            num[f"fair_{key}_wins"] = f"{wins}/{len(rs)}"
            num[f"fair_{key}_loo"] = f"{min(loo):+.1f} {max(loo):+.1f}"
        f.write("\\bottomrule\n\\end{tabular}\n")

    # ---- the pooled set against every baseline, and the model's cost
    tot = {c: sum(int(r[c]) for r in distinct) for c in base_cols + ["lp_base", "lp_best", "raw"]}
    for c, v in tot.items():
        num[f"pooled_{c}"] = v
    for c in base_cols:
        num[f"pooled_vs_{c}"] = f"{pct(tot['lp_best'], tot[c]):+.1f}"
    with open(os.path.join(out, "tab_size.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\n")
        f.write(" & & \\multicolumn{1}{c}{Lorapack} & \\multicolumn{1}{c}{Best one} & \\multicolumn{2}{c}{Break-even volume, MB} \\\\\n")
        f.write("Data like & MB & + model, MB & baseline, MB & one baseline & per file \\\\\n\\midrule\n")
        for key, label, rs in sets:
            if not rs:
                continue
            raw = sum(int(r["raw"]) for r in rs)
            lp = sum(int(r["lp_best"]) for r in rs)
            one = min(sum(int(r[c]) for r in rs) for c in base_cols)
            each = sum(per_file_best(r, base_cols) for r in rs)

            def volume(ref):    # raw bytes at which the saving over `ref` equals the size of the model
                return MODEL_BYTES * raw / (ref - lp) / 1e6 if ref > lp else None

            v1, v2 = volume(one), volume(each)
            cell = lambda v: "never" if v is None else (f"{v:,.0f}")
            if key == "text":
                f.write("\\midrule\n")
            f.write(f"{label} & {raw / 1e6:.2f} & {(lp + MODEL_BYTES) / 1e6:.2f} & {one / 1e6:.2f} & {cell(v1)} & {cell(v2)} \\\\\n")
            num[f"breakeven_{key}_one"] = cell(v1)
            num[f"breakeven_{key}_each"] = cell(v2)
            num[f"size_{key}_with_model"] = lp + MODEL_BYTES
        f.write("\\bottomrule\n\\end{tabular}\n")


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

    fair_tables(out, rows, base_cols, num)

    # ---- where the gain comes from: the base model, transmitted adapters, online adaptation
    orows_all = {}
    for p in sorted(glob.glob(os.path.join(rd, "online", "*.tsv"))):
        with open(p) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                orows_all[(r["suite"], r["file"])] = int(r["online_1"])
    with open(os.path.join(out, "tab_adapters.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n")
        f.write(" & & Base model & \\multicolumn{3}{c}{Transmitted adapters} & Online \\\\\n")
        f.write("Suite & Files & vs.\\ baseline & used & gain & on used & gain \\\\\n\\midrule\n")
        for k, label, _ in SUITES:
            rs = by[k]
            if not rs:
                continue
            used = [r for r in rs if int(r["lp_best"]) < int(r["lp_base"])]
            gb = -pct(tot[k]["lp_best"], tot[k]["lp_base"])
            gb = 0.0 if abs(gb) < 0.005 else gb
            gu = -pct(sum(int(r["lp_best"]) for r in used), sum(int(r["lp_base"]) for r in used)) if used else 0.0
            vs = pct(tot[k]["lp_base"], min(tot[k][c] for c in base_cols))
            online = "---"
            if all((r["suite"], r["file"]) in orows_all or (r["suite"], r["file"]) in DUPLICATE for r in rs):
                on = sum(min(orows_all.get((r["suite"], r["file"]), orows_all.get(("canterbury", "ptt5"))), int(r["lp_base"])) for r in rs)
                online = f"{-pct(on, tot[k]['lp_base']):.2f}\\%"
                num[f"online_gain_{k}"] = online.rstrip("\\%")
            f.write(f"{label} & {len(rs)} & {signed(vs)}\\% & {len(used)} & {gb:.2f}\\% & {gu:.2f}\\% & {online} \\\\\n")
            num[f"base_vs_best_{k}"] = f"{vs:+.1f}"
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
            f.write("\\noindent\\begin{minipage}{\\textwidth}\\centering\\textbf{" + label + "}\\\\[2pt]\n\\scriptsize\\setlength{\\tabcolsep}{3pt}\n")
            f.write("\\begin{tabular}{@{}l" + "r" * (len(cols) + 1) + "l@{}}\n\\toprule\n")
            f.write("File & Raw & " + " & ".join(HEAD[c] for c in cols) + " & ok \\\\\n\\midrule\n")
            for r in rs:
                v = {c: int(r[c]) for c in cols + ["raw"]}
                best = min(v[c] for c in cols)
                cells = [(f"{v[c]:,}" if v[c] != best else f"\\textbf{{{v[c]:,}}}") for c in cols]
                name = r["file"].replace("_", "\\_") + (" (bin.)" if r["file"] in BINARY else "")
                f.write(f"\\tool{{{name}}} & {v['raw']:,} & " + " & ".join(cells) + " & " + ("ok" if r["ok"] == "ok" else "FAIL") + " \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n\\end{minipage}\\par\\bigskip\n")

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

    # ---- seeds: the adapter search (seed 0 is the main run)
    seeds = {0: {(r["suite"], r["file"]): int(r["lp_best"]) for r in rows}}
    for d in sorted(glob.glob(os.path.join(rd, "seed*"))):
        seeds[int(os.path.basename(d)[4:])] = {(r["suite"], r["file"]): int(r["lp_best"]) for r in load(d)}

    # ---- online adaptation
    def load_online(d):
        got = []
        for p in sorted(glob.glob(os.path.join(d, "*.tsv"))):
            with open(p) as fh:
                got += list(csv.DictReader(fh, delimiter="\t"))
        return got

    orows = load_online(os.path.join(rd, "online"))
    main_by = {(r["suite"], r["file"]): r for r in rows}
    online = {}     # seed -> file -> bytes of the fixed configuration, the base-only output if that is smaller
    for seed, d in [(0, "online")] + [(int(os.path.basename(p)[11:]), os.path.basename(p)) for p in sorted(glob.glob(os.path.join(rd, "online_seed*")))]:
        got = {}
        for r in load_online(os.path.join(rd, d)):
            k = (r["suite"], r["file"])
            if k in main_by and k not in DUPLICATE:
                assert r["ok"] == "ok", (d, k)
                got[k] = min(int(r["online_1"]), int(main_by[k]["lp_base"]))
        if got:
            online[seed] = got

    nseeds = max(len(seeds), len(online))
    if nseeds > 1:
        sel = (("enwik8", lambda k: k[0] == "enwik8"),
               ("Text-like corpus", lambda k: k[0] in CORPORA and k[1] not in BINARY and k not in DUPLICATE),
               ("Binary corpus", lambda k: k[0] in CORPORA and k[1] in BINARY and k not in DUPLICATE))
        with open(os.path.join(out, "tab_seeds.tex"), "w") as f:
            f.write("\\begin{tabular}{@{}llr" + "r" * nseeds + "rr@{}}\n\\toprule\n")
            f.write("Files & Mode & N & " + " & ".join(f"seed {s}" for s in range(nseeds)) + " & spread & max file \\\\\n\\midrule\n")
            totals = {}
            for name, fn in sel:
                for mode, table in (("transmitted", seeds), ("online", online)):
                    if not table:
                        continue
                    every = set.intersection(*[set(t) for t in table.values()])
                    ks = [k for k in main_by if fn(k) and k in every]
                    used = sorted(table)
                    if not ks or len(used) < 2:
                        continue
                    tots = [sum(table[s][k] for k in ks) for s in used]
                    totals[(name, mode)] = (ks, tots)
                    spread = 100.0 * (max(tots) - min(tots)) / (sum(tots) / len(tots))
                    fmax = max(100.0 * (max(table[s][k] for s in used) - min(table[s][k] for s in used)) / (sum(table[s][k] for s in used) / len(used)) for k in ks)
                    cells = [f"{t:,}" for t in tots] + ["---"] * (nseeds - len(tots))
                    f.write(f"{name} & {mode} & {len(ks)} & " + " & ".join(cells) + f" & {spread:.2f}\\% & {fmax:.2f}\\% \\\\\n")
                    key = f"{name.split()[0].lower()}_{mode}"
                    num[f"seed_n_{key}"] = len(ks)
                    num[f"seed_spread_{key}"] = f"{spread:.2f}"
                    num[f"seed_maxfile_{key}"] = f"{fmax:.2f}"
                    num[f"seed_mean_{key}"] = f"{sum(tots) / len(tots):.0f}"
            f.write("\\bottomrule\n\\end{tabular}\n")
        for name, _ in sel:     # online against transmitted, seed means and the range over all seed pairs
            if (name, "online") in totals and (name, "transmitted") in totals:
                (ka, a), (kb, b) = totals[(name, "online")], totals[(name, "transmitted")]
                assert sorted(ka) == sorted(kb), name
                key = name.split()[0].lower()
                num[f"seeds_online_vs_trans_{key}"] = f"{pct(sum(a) / len(a), sum(b) / len(b)):+.2f}"
                num[f"seeds_online_vs_trans_{key}_range"] = f"{pct(min(a), max(b)):+.2f} {pct(max(a), min(b)):+.2f}"
        num["seeds"] = nseeds

    if orows:
        ncfg = len([c for c in orows[0] if c.startswith("online_")])
        with open(os.path.join(out, "tab_online.tex"), "w") as f:
            f.write("\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\n")
            f.write("Files & N & base only & transmitted & online (fixed) & either$^{\\dagger}$ & online (best of " + str(ncfg) + ")$^{*}$ & online used \\\\\n\\midrule\n")
            for name, grp in (("Text-like", [r for r in orows if r["file"] not in BINARY]), ("Binary", [r for r in orows if r["file"] in BINARY])):
                grp = [r for r in grp if (r["suite"], r["file"]) in main_by and (r["suite"], r["file"]) not in DUPLICATE]
                if not grp:
                    continue
                base = sum(int(main_by[(r["suite"], r["file"])]["lp_base"]) for r in grp)
                trans = sum(int(main_by[(r["suite"], r["file"])]["lp_best"]) for r in grp)
                fixed = sum(min(int(r["online_1"]), int(main_by[(r["suite"], r["file"])]["lp_base"])) for r in grp)
                either = sum(min(int(r["online_1"]), int(main_by[(r["suite"], r["file"])]["lp_best"])) for r in grp)
                bestg = sum(min(min(int(r[f"online_{i}"]) for i in range(1, ncfg + 1)), int(main_by[(r["suite"], r["file"])]["lp_base"])) for r in grp)
                used = sum(1 for r in grp if int(r["online_1"]) < int(main_by[(r["suite"], r["file"])]["lp_base"]))
                f.write(f"{name} & {len(grp)} & {base:,} & {trans:,} & {fixed:,} & {either:,} & {bestg:,} & {used} \\\\\n")
                key = name.lower().replace("-", "_")
                num[f"online_{key}_n"] = len(grp)
                num[f"online_{key}_fixed_gain"] = f"{-pct(fixed, base):.1f}"
                num[f"online_{key}_grid_gain"] = f"{-pct(bestg, base):.1f}"
                num[f"online_{key}_trans_gain"] = f"{-pct(trans, base):.1f}"
                num[f"online_{key}_fixed_vs_trans"] = f"{pct(fixed, trans):+.1f}"
                num[f"online_{key}_grid_vs_trans"] = f"{pct(bestg, trans):+.1f}"
                num[f"online_{key}_either_vs_trans"] = f"{pct(either, trans):+.2f}"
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
    if len(sys.argv) > 3:
        MODEL_BYTES = int(sys.argv[3])
    main(sys.argv[1], sys.argv[2])
