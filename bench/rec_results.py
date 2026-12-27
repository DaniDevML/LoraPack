"""Puts the recurrent base's test results into the layout bench/make_tables.py reads.

    python -I bench/rec_results.py        (run from the repository root)

Reads bench/results_rec_fair/test.tsv (the mode comparison, bench/run_fair.sh), bench/results_rec/test.tsv (the base
model alone without the fall-back to raw storage), bench/results/<suite>.tsv (the compressors that use no training
data) and bench/results_rec/dict.tsv (zstd with the dictionaries trained on the recurrent base's training data), and
writes bench/results_rec/main/<suite>.tsv and main/online/<suite>.tsv. "lp_best" is the two-part arm: the base model
alone or with a transmitted adapter, whichever is smaller. calgary/pic is canterbury/ptt5 under another name, so it
takes that file's row.
"""
import csv
import os

SUITES = ["enwik8", "web", "python", "canterbury", "calgary", "silesia1m"]
OUT = os.path.join("bench", "results_rec", "main")
PLAIN = ["gzip", "bzip2", "xz", "zstd", "brotli", "ppmd"]
DICTS = ["zstd_dict_small", "zstd_dict_large"]
COLS = ["suite", "file", "raw", "gzip", "bzip2", "xz", "zstd", "zstd_dict_small", "zstd_dict_large", "brotli", "ppmd",
        "lp_base", "lp_base_uncapped", "lp_best", "ok"]


def table(path):
    with open(path, encoding="utf-8") as f:
        return {(r["suite"], r["file"]): r for r in csv.DictReader(f, delimiter="\t")}


def write(path, cols, rows):
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    os.makedirs(os.path.join(OUT, "online"), exist_ok=True)
    fair = table(os.path.join("bench", "results_rec_fair", "test.tsv"))
    alone = table(os.path.join("bench", "results_rec", "test.tsv"))
    dicts = table(os.path.join("bench", "results_rec", "dict.tsv"))
    same = {("calgary", "pic"): ("canterbury", "ptt5")}
    for suite in SUITES:
        plain = table(os.path.join("bench", "results", suite + ".tsv"))
        rows, online = [], []
        for key, old in plain.items():
            run = same.get(key, key)
            r = fair[run]
            assert int(r["raw"]) == int(old["raw"]), key
            row = {c: old[c] for c in ["suite", "file", "raw"] + PLAIN}
            row.update({c: dicts[run][c] for c in DICTS})
            row.update(lp_base=r["base"], lp_base_uncapped=alone[run]["compressed"], lp_best=r["two_part"], ok="ok")
            rows.append(row)
            online.append({"suite": suite, "file": key[1], "online_1": r["online_fixed"], "ok": "ok"})
        write(os.path.join(OUT, suite + ".tsv"), COLS, rows)
        write(os.path.join(OUT, "online", suite + ".tsv"), ["suite", "file", "online_1", "ok"], online)
        print(suite, len(rows))


if __name__ == "__main__":
    main()
