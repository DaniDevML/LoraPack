#!/usr/bin/env python3
"""LaTeX fragment and numbers for the comparison of base models (MLP, GRU, int8) in paper/paper.tex.

    python -I bench/make_variant_tables.py <out-dir>        (run from the repository root)

Reads bench/results (MLP, from bench/bench.sh), bench/results_mlp_output_only (MLP, adapters on the output layer only), bench/results_gru
(GRU base, adapters on the output layer only) and bench/results_q8/q8.tsv (int8 model, from bench/q8_run.py). Only files present in every set
are used: Calgary's `pic` (byte-identical to Canterbury's `ptt5`) was not run for the GRU and the output-only MLP, so it is left out here.
Writes tab_variants.tex and variants_numbers.txt.
"""
import csv, glob, os, sys

SUITES = [("enwik8", "enwik8 test (5 MB)"), ("web", "C4 web text (20 files)"), ("python", "Python (CodeParrot)"),
          ("canterbury", "Canterbury"), ("calgary", "Calgary (without \\tool{pic})"), ("silesia1m", "Silesia (first 1 MiB)")]


def load(d, col):
    rows = {}
    paths = [d] if d.endswith(".tsv") else sorted(glob.glob(os.path.join(d, "*.tsv")))
    for p in paths:
        with open(p) as f:
            rd = csv.DictReader(f, delimiter="\t")
            if not rd.fieldnames or col not in rd.fieldnames or "suite" not in rd.fieldnames:
                continue
            for r in rd:
                assert r["ok"] == "ok", (p, r["file"])
                rows[(r["suite"], r["file"])] = (int(r["raw"]), int(r[col]))
    return rows


def main(out):
    os.makedirs(out, exist_ok=True)
    sets = [("mlp_base", load("bench/results", "lp_base")), ("mlp_best", load("bench/results", "lp_best")),
            ("mlp_out", load("bench/results_mlp_output_only", "lp_best")),
            ("gru_base", load("bench/results_gru", "lp_base")), ("gru_best", load("bench/results_gru", "lp_best")),
            ("q8", load("bench/results_q8/q8.tsv", "q8"))]
    common = set.intersection(*[set(r) for _, r in sets])
    S = dict(sets)

    def bpb(name, keys):
        raw = sum(S["mlp_base"][k][0] for k in keys)
        return 8.0 * sum(S[name][k][1] for k in keys) / raw

    def tot(name, keys):
        return sum(S[name][k][1] for k in keys)

    rows = [(label, [k for k in common if k[0] == s]) for s, label in SUITES]
    rows.append(("All 83 files", sorted(common)))
    cols = ["mlp_base", "mlp_best", "mlp_out", "gru_base", "gru_best", "q8"]
    with open(os.path.join(out, "tab_variants.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\n")
        f.write("Suite & Bytes & MLP & MLP & MLP & GRU & GRU & int8 \\\\\n")
        f.write(" & & base & +LoRA & +LoRA out & base & +LoRA out & 12M \\\\\n\\midrule\n")
        for label, keys in rows:
            raw = sum(S["mlp_base"][k][0] for k in keys)
            v = [bpb(c, keys) for c in cols]
            lo = min(v[0], v[3], v[5])  # models without adapters compete on the base columns
            cells = []
            for i, x in enumerate(v):
                s = f"{x:.3f}"
                if i in (0, 3, 5) and abs(x - lo) < 1e-12:
                    s = "\\textbf{" + s + "}"
                cells.append(s)
            if label == "All 83 files":
                f.write("\\midrule\n")
            f.write(f"{label} & {raw:,} & " .replace(",", "\\,") + " & ".join(cells) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    n = {}
    for k in ("gru_best", "mlp_out", "mlp_best"):
        keys = sorted(common)
        base = "gru_base" if k == "gru_best" else "mlp_base"
        n[k + "_used"] = sum(S[k][x][1] < S[base][x][1] for x in keys)
        n[k + "_saved"] = sum(S[base][x][1] - S[k][x][1] for x in keys)
    e = [k for k in common if k[0] == "enwik8"]
    n["enwik8_bytes"] = {c: tot(c, e) for c in cols}
    n["files"] = len(common)
    with open(os.path.join(out, "variants_numbers.txt"), "w") as f:
        for k, v in n.items():
            f.write(f"{k}: {v}\n")
    print(open(os.path.join(out, "variants_numbers.txt")).read())


if __name__ == "__main__":
    main(sys.argv[1])
