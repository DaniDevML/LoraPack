"""Collects the rows of bench/study.sh into one table and reports the arms by file size.

    python -I bench/study_table.py <rows-dir> <bench/results> <out.tsv> [<sizes.tex> [<suites.tex>]]

Every search arm may fall back on the base model alone or on raw storage, as the compressor itself does; the online
configuration fixed in advance only on raw storage. calgary/pic is left out (it is the same file as canterbury/ptt5).
"""
import csv
import glob
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # -I leaves the script's directory off the path
from make_tables import BINARY, CORPORA, interval  # noqa: E402

GROUPS = [("enwik8", "enwik8 test"), ("web", "C4 web text"), ("python", "Python"), ("canterbury", "Canterbury"),
          ("calgary", "Calgary (no pic)"), ("silesia1m", "Silesia (first 1 MiB)"), ("text", "Text-like corpus files"),
          ("binary", "Binary corpus files"), ("all", "All files")]
RAW_HEADER = 8  # bytes of a stored-raw file before the data
ARMS = ["base", "two_part", "online_fixed", "online", "hybrid"]
BINS = [("under 10 KB", 0, 10_000), ("10-50 KB", 10_000, 50_000), ("50-200 KB", 50_000, 200_000),
        ("200-600 KB", 200_000, 600_000), ("600 KB-1.5 MB", 600_000, 1_500_000)]
CLASSICAL = ["gzip", "bzip2", "xz", "zstd", "zstd_dict_small", "zstd_dict_large", "brotli", "ppmd"]
IN_DISTRIBUTION = {"enwik8", "web", "python"}
NAMES = {"zstd_dict_small": "zstd+d", "zstd_dict_large": "zstd+D", "ppmd": "PPMd", "xz": "xz", "brotli": "brotli",
         "bzip2": "bzip2", "gzip": "gzip", "zstd": "zstd"}


def read_rows(directory):
    rows = []
    for path in sorted(glob.glob(os.path.join(directory, "*.row"))):
        with open(path, encoding="utf-8") as f:
            c = f.read().rstrip("\n").split("\t")
        suite, name, raw = c[0], os.path.basename(c[1]), int(c[2])
        if c[-3] != "ok":
            sys.exit(f"{path}: round trip failed")
        size = {k: int(c[3 + 2 * i]) for i, k in enumerate(["base", "sent", "online_fixed", "online", "hybrid"])}
        label = {k: c[4 + 2 * i] for i, k in enumerate(["base", "sent", "online_fixed", "online", "hybrid"])}
        stored = raw + RAW_HEADER
        base = min(size["base"], stored)
        rows.append({"suite": suite, "file": name, "raw": raw, "base": base,
                     "two_part": min(size["sent"], base), "online_fixed": min(size["online_fixed"], stored),
                     "online": min(size["online"], base), "hybrid": min(size["hybrid"], base),
                     "sent_config": label["sent"], "online_config": label["online"], "hybrid_config": label["hybrid"],
                     "seconds": float(c[-1])})
    return rows


def classical(results):
    out = {}
    for path in glob.glob(os.path.join(results, "*.tsv")):
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if "ppmd" in r:
                    out[(r["suite"], r["file"])] = {k: int(r[k]) for k in CLASSICAL}
    return out


def summary(rows, base):
    """(group, bin, files, raw bytes, {arm: bits per byte}, best classical name, its bits per byte)"""
    out = []
    for group, member in [("in-distribution", True), ("other data", False), ("all", None)]:
        part = [r for r in rows if member is None or (r["suite"] in IN_DISTRIBUTION) == member]
        for label, lo, hi in BINS + [("all sizes", 0, 10**12)]:
            sel = [r for r in part if lo <= r["raw"] < hi]
            if not sel:
                continue
            raw = sum(r["raw"] for r in sel)
            bpb = {a: 8 * sum(r[a] for r in sel) / raw for a in ARMS}
            tot = {k: sum(base[(r["suite"], r["file"])][k] for r in sel) for k in CLASSICAL}
            best = min(tot, key=tot.get)
            out.append((group, label, len(sel), raw, bpb, best, 8 * tot[best] / raw))
    return out


def group(rows, key):
    if key == "all":
        return rows
    if key in ("text", "binary"):
        return [r for r in rows if r["suite"] in CORPORA and (r["file"] in BINARY) == (key == "binary")]
    return [r for r in rows if r["suite"] == key]


def by_suite(rows, base, tex):
    """The arms per suite and data type against the best single baseline and the best baseline of each file."""
    print("\n| files | n | base | two-part | online fixed | online search | hybrid | best single | best per file "
          "| two-part vs per file, 95% | online search vs per file, 95% |")
    print("|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|")
    lines = [r"\begin{tabular}{@{}lrrrrrrlr@{}}", r"\toprule",
             r" & & & & \multicolumn{2}{c}{Online} & & \multicolumn{2}{c}{Best baseline} \\",
             r"Files & N & Base & Two-part & fixed & search & Hybrid & single & per file \\", r"\midrule"]
    for key, title in GROUPS:
        sel = group(rows, key)
        raw = sum(r["raw"] for r in sel)
        bpb = {a: 8 * sum(r[a] for r in sel) / raw for a in ARMS}
        tot = {k: sum(base[(r["suite"], r["file"])][k] for r in sel) for k in CLASSICAL}
        single = min(tot, key=tot.get)
        each = [min(base[(r["suite"], r["file"])][k] for k in CLASSICAL) + 1 for r in sel]  # one byte names it
        ci = {a: interval([(r[a], e) for r, e in zip(sel, each)]) for a in ("two_part", "online")}
        cells = " | ".join(f"{bpb[a]:.3f}" for a in ARMS)
        spans = " | ".join(f"{100 * (sum(r[a] for r in sel) / sum(each) - 1):+.1f} [{lo:+.1f}, {hi:+.1f}]"
                           for a, (lo, hi) in ci.items())
        e = 8 * sum(each) / raw
        print(f"| {title} | {len(sel)} | {cells} | {8 * tot[single] / raw:.3f} ({single}) | {e:.3f} | {spans} |")
        low = min(list(bpb.values()) + [8 * tot[single] / raw, e])
        bold = lambda v: rf"\textbf{{{v:.3f}}}" if v == low else f"{v:.3f}"
        if key in ("canterbury", "text"):
            lines.append(r"\midrule")
        if key == "all":
            lines.append(r"\midrule")
        lines.append(rf"{title} & {len(sel)} & " + " & ".join(bold(bpb[a]) for a in ARMS)
                     + rf" & {bold(8 * tot[single] / raw)} ({NAMES[single]}) & {bold(e)} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(tex, "w", newline="\n", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def wins(rows):
    """Per size bin: on how many files each arm is the strictly smallest of the adaptive arms and the base."""
    print("\n| size | n | " + " | ".join(ARMS) + " | tied |")
    for label, lo, hi in BINS:
        sel = [r for r in rows if lo <= r["raw"] < hi]
        count = dict.fromkeys(ARMS, 0)
        tied = 0
        for r in sel:
            low = min(r[a] for a in ARMS)
            who = [a for a in ARMS if r[a] == low]
            if len(who) == 1:
                count[who[0]] += 1
            else:
                tied += 1
        print(f"| {label} | {len(sel)} | " + " | ".join(str(count[a]) for a in ARMS) + f" | {tied} |")


def main():
    rows_dir, results, out_tsv = sys.argv[1:4]
    rows = [r for r in read_rows(rows_dir) if (r["suite"], r["file"]) != ("calgary", "pic")]
    base = classical(results)
    cols = ["suite", "file", "raw"] + ARMS + ["sent_config", "online_config", "hybrid_config", "seconds"]
    with open(out_tsv, "w", newline="\n", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    table = summary(rows, base)
    print("| files | size | n | bytes | base | two-part | online fixed | online search | hybrid | best classical |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for group, label, n, raw, bpb, best, b in table:
        cells = " | ".join(f"{bpb[a]:.3f}" for a in ARMS)
        print(f"| {group} | {label} | {n} | {raw:,} | {cells} | {b:.3f} ({best}) |")
    print(f"\n{len(rows)} files, {sum(r['seconds'] for r in rows) / 3600:.1f} h of single-core time")
    wins(rows)
    if len(sys.argv) > 5:
        by_suite(rows, base, sys.argv[5])
    if len(sys.argv) > 4:
        lines = [r"\begin{tabular}{@{}lrrrrrrl@{}}", r"\toprule",
                 r"File size & Files & Base & Two-part & Online, fixed & Online, search & Hybrid & Best classical \\"]
        last = None
        for group, label, n, raw, bpb, best, b in table:
            if group != last:
                title = {"in-distribution": "In-distribution", "other data": "Other data", "all": "All files"}[group]
                lines += [r"\midrule", rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{title}}}}} \\"]
                last = group
            low = min(bpb[a] for a in ARMS)
            cells = " & ".join(rf"\textbf{{{bpb[a]:.3f}}}" if bpb[a] == low else f"{bpb[a]:.3f}" for a in ARMS)
            lines.append(rf"{label.replace('-', '--')} & {n} & {cells} & {b:.3f} ({NAMES[best]}) \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        with open(sys.argv[4], "w", newline="\n", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
