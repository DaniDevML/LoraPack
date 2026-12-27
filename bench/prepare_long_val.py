"""Long validation files (several MB each) for the work on long files. Nothing here is test data.

    python -I bench/prepare_long_val.py <data-root> <out-dir>

binary: regular files of the three Debian packages that bench/prepare_data_v2.py holds out of training (VAL_PACKAGES),
        compressed content skipped as for the training data, concatenated in archive order;
text:   the enwik8 validation pieces and the C4 validation documents of the first data set, each concatenated.
Downloaded archives are only read as data.
"""
import glob
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # -I leaves the script's directory off the path
from prepare_data_v2 import MB, VAL_PACKAGES, bin_pieces  # noqa: E402

LIMIT = 6 * MB


def main():
    root, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)

    def put(name, pieces):
        data = b"".join(pieces)[:LIMIT]
        with open(os.path.join(out, name), "wb") as f:
            f.write(data)
        print(f"{name}\t{len(data):,} bytes")

    for package in VAL_PACKAGES:
        debs = glob.glob(os.path.join(root, "v2", "raw", "deb", package + "_*.deb"))
        if len(debs) != 1:
            sys.exit(f"{package}: expected one package file, found {len(debs)}")
        put(f"{package}.bin", bin_pieces(debs[0], LIMIT))
    for suite, name in (("enwik8", "enwik8.txt"), ("web", "web.txt")):
        put(name, (open(p, "rb").read() for p in sorted(glob.glob(os.path.join(root, "val", suite, "*")))))


if __name__ == "__main__":
    main()
