#!/usr/bin/env python3
"""Spread of the base-model comparison (MLP, GRU, int8; no adapters) over three training seeds.

    python -I bench/seed_table.py <out.tex> [<scores-dir>]        (run from the repository root)

<scores-dir> is the output of bench/score_seeds.sh for seeds 43 and 44; when given, it is first gathered into
bench/results_seeds/ (one TSV per model and seed, and val.tsv). Seed 42 is the model of the other tables: its sizes are read
from bench/results, bench/results_gru and bench/results_q8 and its validation figures from VAL42 below. Writes a LaTeX table of
mean and sample standard deviation over the seeds, and prints every seed and the per-seed differences to the MLP.
"""
import csv, glob, os, re, statistics, sys

SUITES = [("enwik8", "enwik8 test (5 MB)"), ("web", "C4 web text (20 files)"), ("python", "Python (CodeParrot)"),
          ("canterbury", "Canterbury"), ("calgary", "Calgary (without \\tool{pic})"), ("silesia1m", "Silesia (first 1 MiB)")]
MODELS = [("mlp", "MLP"), ("gru", "GRU"), ("int8", "int8 12M")]
SEEDS = [42, 43, 44]
# seed 42 on the validation split (docs/recurrent-base.md, docs/int8-gpu.md): enwik8, python, web, pooled
VAL42 = {"mlp": (1.7396, 1.2496, 1.9598, 1.7409), "gru": (1.5524, 1.3492, 1.8862, 1.5928), "int8": (1.664, 1.186, 1.869, 1.663)}
VALSUITES = ["enwik8", "python", "web"]
STORE = os.path.join("bench", "results_seeds")


def gather(src):
    os.makedirs(STORE, exist_ok=True)
    val = []
    for m, _ in MODELS:
        for s in SEEDS[1:]:
            name = f"{m}_s{s}"
            rows = sorted(open(p).read() for p in glob.glob(os.path.join(src, name, "*.row")))
            assert len(rows) == 83, (name, len(rows))
            with open(os.path.join(STORE, name + ".tsv"), "w", newline="\n") as f:
                f.write("suite\tfile\traw\tcompressed\tok\n" + "".join(rows))
            for v in VALSUITES:
                text = open(os.path.join(src, name, f"val_{v}.txt")).read()
                hit = re.search(rf"^\s*{v}\s+(\d+) bytes\s+([0-9.]+) bits/byte", text, re.M)
                val.append((name, v, hit.group(1), hit.group(2)))
    with open(os.path.join(STORE, "val.tsv"), "w", newline="\n") as f:
        f.write("model\tsuite\tbytes\tbits_per_byte\n" + "".join("\t".join(r) + "\n" for r in val))


def read(paths, col):
    rows = {}
    for p in paths:
        with open(p) as f:
            rd = csv.DictReader(f, delimiter="\t")
            if not rd.fieldnames or col not in rd.fieldnames or "suite" not in rd.fieldnames:
                continue
            for r in rd:
                assert r["ok"] == "ok", (p, r["file"])
                rows[(r["suite"], r["file"])] = (int(r["raw"]), int(r[col]))
    return rows


def main(out, src=None):
    if src:
        gather(src)
    S = {("mlp", 42): read(sorted(glob.glob("bench/results/*.tsv")), "lp_base"),
         ("gru", 42): read(sorted(glob.glob("bench/results_gru/*.tsv")), "lp_base"),
         ("int8", 42): read(["bench/results_q8/q8.tsv"], "q8")}
    for m, _ in MODELS:
        for s in SEEDS[1:]:
            S[(m, s)] = read([os.path.join(STORE, f"{m}_s{s}.tsv")], "compressed")
    keys = sorted(S[("mlp", 43)])
    assert len(keys) == 83
    for k, r in S.items():
        assert all(x in r and r[x][0] == S[("mlp", 43)][x][0] for x in keys), k

    bpb = {}  # (model, seed) -> {row name: bits per byte}
    for k, r in S.items():
        bpb[k] = {}
        for s, _ in SUITES + [("all", "")]:
            sel = [x for x in keys if s == "all" or x[0] == s]
            bpb[k][s] = 8.0 * sum(r[x][1] for x in sel) / sum(r[x][0] for x in sel)

    val = {(m, 42): VAL42[m][3] for m, _ in MODELS}
    size, vals = {}, {}
    with open(os.path.join(STORE, "val.tsv")) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            size[r["suite"]] = int(r["bytes"])
            vals[(r["model"], r["suite"])] = float(r["bits_per_byte"])
    for m, _ in MODELS:
        for s in SEEDS[1:]:
            val[(m, s)] = sum(vals[(f"{m}_s{s}", v)] * size[v] for v in VALSUITES) / sum(size[v] for v in VALSUITES)

    def cell(v):
        return f"{statistics.mean(v):.3f} $\\pm$ {statistics.stdev(v):.3f}"

    with open(out, "w", newline="\n") as f:
        f.write("\\begin{tabular}{@{}lccc@{}}\n\\toprule\n")
        f.write("Suite & " + " & ".join(label for _, label in MODELS) + " \\\\\n\\midrule\n")
        f.write("Validation split & " + " & ".join(cell([val[(m, s)] for s in SEEDS]) for m, _ in MODELS) + " \\\\\n\\midrule\n")
        for s, label in SUITES + [("all", "All 83 files")]:
            if s == "all":
                f.write("\\midrule\n")
            f.write(f"{label} & " + " & ".join(cell([bpb[(m, n)][s] for n in SEEDS]) for m, _ in MODELS) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    print("bits per byte at seeds 42, 43, 44")
    for s, _ in SUITES + [("all", "")]:
        print(f"{s:<11}" + "  ".join(f"{m} " + "/".join(f"{bpb[(m, n)][s]:.3f}" for n in SEEDS) for m, _ in MODELS))
    print(f"{'validation':<11}" + "  ".join(f"{m} " + "/".join(f"{val[(m, n)]:.4f}" for n in SEEDS) for m, _ in MODELS))
    print("\ndifference to the MLP of the same seed, per cent")
    for m, _ in MODELS[1:]:
        for s, _ in SUITES + [("all", "")]:
            d = [100 * (bpb[(m, n)][s] / bpb[("mlp", n)][s] - 1) for n in SEEDS]
            print(f"{m:<5}{s:<11}" + "  ".join(f"{x:+6.2f}" for x in d))
    print("\nlargest relative spread (max - min) / mean over seeds, per cent")
    for m, _ in MODELS:
        sp = {s: 100 * (max(v) - min(v)) / statistics.mean(v) for s, _ in SUITES + [("all", "")] for v in [[bpb[(m, n)][s] for n in SEEDS]]}
        print(f"{m:<5}" + "  ".join(f"{s} {x:.2f}" for s, x in sp.items()))


if __name__ == "__main__":
    main(*sys.argv[1:])
