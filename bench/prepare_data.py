#!/usr/bin/env python3
"""Download the public datasets used for training and evaluation and build fixed splits.

    python -I bench/prepare_data.py <data-root>

Nothing on the local machine is used. Everything is fetched from the public sources below and verified
(sizes; SHA-256 of every download is recorded in <data-root>/manifest.json).

Splits (no file or byte range appears in more than one of train / val / test):

  train/   enwik8[0, 90 MB)  +  C4-en train (first ~65 MB of text)  +  CodeParrot-clean train (Python, ~65 MB)
  val/     enwik8[90 MB, 95 MB)  +  30 C4-en validation "files"  +  50 CodeParrot-clean valid files
           -> used for every design decision (hyper-parameters, adapter-search settings)
  test/    enwik8[95 MB, 100 MB) as five 1 MB files;  20 other C4-en validation "files";
           25 other CodeParrot-clean valid files;  Canterbury;  Calgary;  Silesia (first 1 MiB of each file)
           -> evaluated after everything else was frozen (the paper records how often)

Requires only the Python standard library and `curl`.
"""
import gzip, hashlib, json, os, random, subprocess, sys, tarfile, zipfile, zlib

HF = "https://huggingface.co/datasets"
# dataset revisions are pinned, and every download must have the SHA-256 recorded in data_manifest.json
C4_REV = "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
PY_TRAIN_REV = "3e6ab65f2864931e041f6a82db9b5a6ec2b71ab4"
PY_VALID_REV = "4db92d2ec0c1b4c41eeb439cfae16854511d9dcd"
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_manifest.json")) as _f:
    PINNED = {k: v["sha256"] for k, v in json.load(_f)["downloads"].items()}
SOURCES = {
    # name: (url, byte range or None)
    "enwik8": ("http://mattmahoney.net/dc/enwik8.zip", None),
    "silesia": ("http://sun.aei.polsl.pl/~sdeor/corpus/silesia.zip", None),
    # the corpus.canterbury.ac.nz host was down when this was prepared; the Internet Archive copy of the same files is used
    "canterbury": ("https://web.archive.org/web/2023id_/http://corpus.canterbury.ac.nz/resources/cantrbry.tar.gz", None),
    "calgary": ("https://web.archive.org/web/2023id_/http://corpus.canterbury.ac.nz/resources/calgary.tar.gz", None),
    # prefixes of gzip'd JSON-lines shards (a truncated gzip stream is decoded up to its end)
    "c4_train": (f"{HF}/allenai/c4/resolve/{C4_REV}/en/c4-train.00000-of-01024.json.gz", 30_000_000),
    "c4_valid": (f"{HF}/allenai/c4/resolve/{C4_REV}/en/c4-validation.00000-of-00008.json.gz", 8_000_000),
    "py_train": (f"{HF}/codeparrot/codeparrot-clean-train/resolve/{PY_TRAIN_REV}/file-000000000001.json.gz", 22_000_000),
    "py_valid": (f"{HF}/codeparrot/codeparrot-clean-valid/resolve/{PY_VALID_REV}/file-000000000054.json.gz", 12_000_000),
}
CANTERBURY = {"alice29.txt": 152089, "asyoulik.txt": 125179, "cp.html": 24603, "fields.c": 11150, "grammar.lsp": 3721,
              "kennedy.xls": 1029744, "lcet10.txt": 426754, "plrabn12.txt": 481861, "ptt5": 513216, "sum": 38240, "xargs.1": 4227}
CALGARY = {"bib": 111261, "book1": 768771, "book2": 610856, "geo": 102400, "news": 377109, "obj1": 21504, "obj2": 246814,
           "paper1": 53161, "paper2": 82199, "pic": 513216, "progc": 39611, "progl": 71646, "progp": 49379, "trans": 93695}
MB = 1_000_000
# one CodeParrot training file is flagged by Windows Defender (and so unreadable on this machine); it is skipped
SKIP_SHA256 = {"22c32e7cb6ac4a842d06c35e1661d9cc5e551de15a5cb57e178a575a889142f3"}
manifest = {"downloads": {}, "files": {}}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(root, name):
    url, rng = SOURCES[name]
    d = os.path.join(root, "raw", name)  # each download gets its own directory
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, os.path.basename(url))
    if not os.path.exists(path):
        cmd = ["curl", "--fail", "-L", "--retry", "3", "-sS", "-o", path + ".part", url]
        if rng:
            cmd[1:1] = ["-r", f"0-{rng - 1}"]
        print("downloading", url, flush=True)
        subprocess.run(cmd, check=True)
        os.replace(path + ".part", path)
    digest = sha256(path)
    if digest != PINNED[name]:
        sys.exit(f"{path}: SHA-256 {digest} differs from the recorded {PINNED[name]}")
    manifest["downloads"][name] = {"url": url, "bytes": os.path.getsize(path), "sha256": digest, "prefix_only": bool(rng)}
    return path


def safe_name(n):
    return not (n.startswith("/") or ".." in n.replace("\\", "/").split("/") or ":" in n)


def extract_zip(path, member):
    with zipfile.ZipFile(path) as z:
        assert safe_name(member) and member in z.namelist()
        return z.read(member)


def extract_tar(path):
    out = {}
    with tarfile.open(path) as t:
        for m in t.getmembers():
            if m.isfile() and safe_name(m.name):
                out[os.path.basename(m.name)] = t.extractfile(m).read()
    return out


def jsonl_gz(path, field):
    """Yield the `field` of every complete JSON line of a (possibly truncated) gzip file."""
    dec, buf = zlib.decompressobj(31), b""
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            buf += dec.decompress(chunk)
            *lines, buf = buf.split(b"\n")
            for ln in lines:
                if ln:
                    yield json.loads(ln)[field]


def put(root, split, suite, name, data):
    d = os.path.join(root, split, suite)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name), "wb") as f:
        f.write(data)
    manifest["files"][f"{split}/{suite}/{name}"] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def log_uniform(rng, lo, hi):
    import math
    return int(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def chunks_of(rng, units, lo, hi):
    """Concatenate consecutive units into pieces of random (log-uniform) target size."""
    cur, target = [], log_uniform(rng, lo, hi)
    size = 0
    for u in units:
        cur.append(u)
        size += len(u)
        if size >= target:
            yield b"".join(cur)
            cur, size, target = [], 0, log_uniform(rng, lo, hi)
    if cur and size >= lo:
        yield b"".join(cur)


def main(root):
    rng = random.Random(20261221)
    paths = {n: fetch(root, n) for n in SOURCES}

    # ---- enwik8: the standard 90M / 5M / 5M split ----
    e8 = extract_zip(paths["enwik8"], "enwik8")
    assert len(e8) == 100_000_000, len(e8)
    manifest["enwik8_md5"] = hashlib.md5(e8).hexdigest()
    for i, c in enumerate(chunks_of(rng, (e8[j:min(j + 16384, 90 * MB)] for j in range(0, 90 * MB, 16384)), 16_000, 1_000_000)):
        put(root, "train", "wiki", f"wiki_{i:05d}.txt", c)
    for i in range(5):
        put(root, "val", "enwik8", f"enwik8_val_{i}.txt", e8[90 * MB + i * MB: 90 * MB + (i + 1) * MB])
        put(root, "test", "enwik8", f"enwik8_test_{i}.txt", e8[95 * MB + i * MB: 95 * MB + (i + 1) * MB])
    del e8

    # ---- C4 (web text) ----
    docs = (t.encode("utf-8") + b"\n\n" for t in jsonl_gz(paths["c4_train"], "text"))
    n = total = 0
    for c in chunks_of(rng, docs, 4_000, 128_000):
        put(root, "train", "web", f"web_{n:05d}.txt", c)
        n, total = n + 1, total + len(c)
        if total >= 65 * MB:
            break
    print("c4 train bytes", total)
    docs = (t.encode("utf-8") + b"\n\n" for t in jsonl_gz(paths["c4_valid"], "text"))
    for i, c in enumerate(chunks_of(rng, docs, 32_000, 32_001)):
        if i >= 50:
            break
        put(root, "val" if i < 30 else "test", "web", f"web_{'val' if i < 30 else 'test'}_{i:02d}.txt", c)

    # ---- CodeParrot-clean (Python source files) ----
    n = total = 0
    for t in jsonl_gz(paths["py_train"], "content"):
        b = t.encode("utf-8")[:1_000_000]
        if len(b) < 200:
            continue
        if hashlib.sha256(b).hexdigest() in SKIP_SHA256:
            n += 1
            continue
        put(root, "train", "python", f"py_{n:06d}.py", b)
        n, total = n + 1, total + len(b)
        if total >= 65 * MB:
            break
    print("python train bytes", total, "files", n)
    cands = [t.encode("utf-8") for t in jsonl_gz(paths["py_valid"], "content")]
    cands = [b for b in cands if 2_000 <= len(b) <= 300_000]
    rng.shuffle(cands)
    for i, b in enumerate(cands[:75]):
        put(root, "val" if i < 50 else "test", "python", f"py_{'val' if i < 50 else 'test'}_{i:02d}.py", b)

    # ---- Canterbury, Calgary, Silesia (benchmark corpora: test only) ----
    for suite, key, sizes in (("canterbury", "canterbury", CANTERBURY), ("calgary", "calgary", CALGARY)):
        files = extract_tar(paths[key])
        # the Calgary archive holds 18 files; the usual benchmark set is the 14 without paper3..paper6
        files = {k: v for k, v in files.items() if k in sizes}
        assert {k: len(v) for k, v in files.items()} == sizes, f"{suite}: unexpected members {sorted(files)}"
        for k, v in sorted(files.items()):
            put(root, "test", suite, k, v)
    with zipfile.ZipFile(paths["silesia"]) as z:
        for nm in sorted(z.namelist()):
            assert safe_name(nm)
            data = z.read(nm)
            put(root, "test", "silesia1m", nm + ".1m", data[:1 << 20])
            put(root, "test_rest", "silesia_rest", nm + ".rest", data[1 << 20:])  # bench/run_unseen.sh

    with open(os.path.join(root, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    for split in ("train", "val", "test"):
        tot = {}
        for k, v in manifest["files"].items():
            s, suite, _ = k.split("/")
            if s == split:
                tot[suite] = tot.get(suite, [0, 0])
                tot[suite][0] += 1
                tot[suite][1] += v["bytes"]
        print(split, {k: f"{a} files, {b:,} B" for k, (a, b) in tot.items()})


if __name__ == "__main__":
    main(sys.argv[1])
