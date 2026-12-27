#!/usr/bin/env python3
"""Tables for the part of Silesia after the first MiB of each file, which no earlier run coded.

    python -I bench/unseen_table.py <sets.tex> <files.tex> [<run-dir>]        (run from the repository root)

<run-dir> is the output of bench/run_unseen.sh, with the rows of bench/run_fair.sh on silesia_2ndmib in
<run-dir>/sample_rows; when given, it is first gathered into bench/results_unseen/ (classical.tsv, full.tsv,
sample.tsv). <sets.tex> compares the arms on the first MiB (coded before), the second MiB and everything after the
first; <files.tex> lists the files of the last set. The printed numbers are the ones quoted in the paper.
"""
import csv
import glob
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # -I leaves the script's directory off the path
from make_tables import BINARY, interval  # noqa: E402
from study_table import ARMS, CLASSICAL, NAMES, RAW_HEADER, classical, read_rows  # noqa: E402

STORE = os.path.join("bench", "results_unseen")
SAMPLE_COLS = ["suite", "file", "raw"] + ARMS + ["sent_config", "online_config", "hybrid_config", "seconds"]
FULL_COLS = ["suite", "file", "raw", "base", "online_fixed", "base_compress_s", "base_decompress_s",
             "online_compress_s", "online_decompress_s"]


def write(name, cols, rows):
    with open(os.path.join(STORE, name), "w", newline="\n", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(path):
    with open(path, encoding="utf-8") as f:
        return [{k: (v if k in ("suite", "file") or k.endswith("config") else float(v) if k.endswith("s") or k == "seconds"
                     else int(v)) for k, v in r.items()} for r in csv.DictReader(f, delimiter="\t")]


def gather(src):
    os.makedirs(STORE, exist_ok=True)
    cl = []
    for path in sorted(glob.glob(os.path.join(src, "classical", "*.row"))):
        with open(path, encoding="utf-8") as f:
            cl.append(dict(zip(["suite", "file", "raw"] + CLASSICAL, f.read().rstrip("\n").split("\t"))))
    assert len(cl) == 24, len(cl)
    write("classical.tsv", ["suite", "file", "raw"] + CLASSICAL, cl)
    sample = read_rows(os.path.join(src, "sample_rows"))
    assert len(sample) == 12, len(sample)
    write("sample.tsv", SAMPLE_COLS, sample)
    full = []
    for r in cl:
        if r["suite"] != "silesia_rest":
            continue
        raw = int(r["raw"])
        row = {"suite": r["suite"], "file": r["file"], "raw": raw}
        for arm, col in (("base", "base"), ("online", "online_fixed")):
            # written only after the output has been decompressed and compared
            with open(os.path.join(src, "full", f"{r['file'][:-5]}.{arm}.ok")) as f:
                size, tc, td = f.read().split()
            row[col] = min(int(size), raw + RAW_HEADER)
            row[arm + "_compress_s"], row[arm + "_decompress_s"] = tc, td
        full.append(row)
    write("full.tsv", FULL_COLS, full)


def bpb(rows, value):
    return 8.0 * sum(value(r) for r in rows) / sum(r["raw"] for r in rows)


def main(sets_tex, files_tex, src=None):
    if src:
        gather(src)
    base = classical(STORE)
    base.update({k: v for k, v in classical(os.path.join("bench", "results")).items() if k[0] == "silesia1m"})
    with open(os.path.join("bench", "results_fair", "test.tsv"), encoding="utf-8") as f:
        first = [dict(r, raw=int(r["raw"]), **{a: int(r[a]) for a in ARMS})
                 for r in csv.DictReader(f, delimiter="\t") if r["suite"] == "silesia1m"]
    second = read(os.path.join(STORE, "sample.tsv"))
    rest = read(os.path.join(STORE, "full.tsv"))
    assert len(first) == len(second) == len(rest) == 12

    ppmd = lambda r: base[(r["suite"], r["file"])]["ppmd"]
    each = lambda r: min(base[(r["suite"], r["file"])][k] for k in CLASSICAL) + 1  # one byte names the compressor
    stem = lambda r: r["file"].rsplit(".", 1)[0]
    is_binary = lambda r: stem(r) + ".1m" in BINARY
    sets = [("First MiB (coded before)", "first MiB", first), ("Second MiB", "second MiB", second),
            ("All after the first", "rest", rest)]

    lines = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
             r" & & & & \multicolumn{2}{c}{Online} & & & Best \\",
             r"Part of each Silesia file & MB & Base & Two-part & fixed & search & Hybrid & PPMd & per file \\", r"\midrule"]
    for title, _, rows in sets:
        cells = {a: bpb(rows, lambda r: r[a]) for a in ARMS if a in rows[0]}
        cells["ppmd"], cells["each"] = bpb(rows, ppmd), bpb(rows, each)
        low = min(cells.values())
        fmt = lambda k: "---" if k not in cells else (rf"\textbf{{{cells[k]:.3f}}}" if cells[k] == low else f"{cells[k]:.3f}")
        lines.append(f"{title} & {sum(r['raw'] for r in rows) / 1e6:.1f} & " + " & ".join(map(fmt, ARMS + ["ppmd", "each"])) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(sets_tex, "w", newline="\n", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    lines = [r"\begin{tabular}{@{}lrrrrl@{}}", r"\toprule", r"File & MB & Base & Online & PPMd & Best classical \\", r"\midrule"]
    total = {k: sum(base[(r["suite"], r["file"])][k] for r in rest) for k in CLASSICAL}
    single = min(total, key=total.get)

    def line(title, rows, best, best_bytes):
        v = [bpb(rows, lambda r: r["base"]), bpb(rows, lambda r: r["online_fixed"]), bpb(rows, ppmd),
             8.0 * best_bytes / sum(r["raw"] for r in rows)]
        low = min(v)
        c = [rf"\textbf{{{x:.3f}}}" if x == low else f"{x:.3f}" for x in v]
        return (f"{title} & {sum(r['raw'] for r in rows) / 1e6:.1f} & {c[0]} & {c[1]} & {c[2]} & {c[3]} ({NAMES[best]})" + r" \\")

    for r in sorted(rest, key=stem):
        sizes = base[(r["suite"], r["file"])]
        best = min(sizes, key=sizes.get)
        lines.append(line(r"\tool{" + stem(r) + "}", [r], best, sizes[best]))
    lines.append(r"\midrule")
    lines.append(line("All 12", rest, single, total[single]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(files_tex, "w", newline="\n", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    for title, short, rows in sets:
        arms = [a for a in ARMS if a in rows[0]]
        print(f"\n== {title}: {sum(r['raw'] for r in rows):,} bytes")
        for part, sel in (("all", rows), ("text", [r for r in rows if not is_binary(r)]),
                          ("binary", [r for r in rows if is_binary(r)])):
            tot = {k: sum(base[(r["suite"], r["file"])][k] for r in sel) for k in CLASSICAL}
            best = min(tot, key=tot.get)
            print(f"  {part:<7}({len(sel):>2}) " + "  ".join(f"{a} {bpb(sel, lambda r: r[a]):.3f}" for a in arms)
                  + f"  ppmd {bpb(sel, ppmd):.3f}  best single {bpb(sel, lambda r: base[(r['suite'], r['file'])][best]):.3f}"
                  + f" ({best})  best per file {bpb(sel, each):.3f}")
        for a in arms:
            for other, ref in (("PPMd", ppmd), ("best per file", each)):
                pairs = [(r[a], ref(r)) for r in rows]
                lo, hi = interval(pairs)
                d = 100 * (sum(x for x, _ in pairs) / sum(y for _, y in pairs) - 1)
                print(f"  {a:<13}vs {other:<14}{d:+6.1f}% [{lo:+.1f}, {hi:+.1f}], smaller on {sum(x < y for x, y in pairs)} of {len(rows)}")
    print("\nsmallest model run of the rest, per file:")
    for r in sorted(rest, key=stem):
        sizes = base[(r["suite"], r["file"])]
        best = min(sizes, key=sizes.get)
        print(f"  {stem(r):<9} base {r['base']:>10,}  online {r['online_fixed']:>10,}  ppmd {sizes['ppmd']:>10,}  "
              f"best {sizes[best]:>10,} ({best})")


if __name__ == "__main__":
    main(*sys.argv[1:])
