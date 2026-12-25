#!/usr/bin/env python3
"""Download the ~8 GB training mix for the recurrent base model and pack it into shards.

    python -I bench/prepare_data_v2.py <data-root>/v2 download
    python -I bench/prepare_data_v2.py <data-root>/v2 pack [shard numbers]     (with numbers: rewrite only those, same contents)

Everything comes from public sources (nothing from the local machine); every download's size and SHA-256 are recorded in
<root>/manifest.json, and Debian packages are checked against the SHA-256 in Debian's package index.

Training mix (8 GB as processed):
  enwik8 bytes 0-90M + enwik9 bytes 100M-1000M   (0.99 GB, each piece used twice: it is the only source in the enwik8 format)
  C4-en *train* shards                            (3.0 GB of text)
  CodeParrot-clean *train* files                  (2.2 GB of Python)
  files from Debian bookworm binary packages      (0.8 GB: executables, libraries, fonts, locale and other data)
enwik8 bytes 90M-100M (validation and test) and the official C4 / CodeParrot validation splits are never read here.

Output: <root>/shards/train_NNN.bytes (documents back to back) and .docs (u64 LE start offsets, then the total), each a random
mix of all sources, so the trainer can read them one after another. <root>/val_bin/ gets files from packages held out of training.
Only the standard library and curl are used. Downloaded archives are treated as data: nothing from them is executed or unpacked to disk.
"""
import gzip, hashlib, io, json, lzma, math, os, random, struct, subprocess, sys, tarfile, zipfile, zlib

MB = 1_000_000
HF = "https://huggingface.co/datasets"
# the dataset revisions and the Debian snapshot are pinned; downloads must match data_manifest_v2.json
DEB = "http://snapshot.debian.org/archive/debian/20261224T000000Z"
C4_REV = "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
PY_REV = "3e6ab65f2864931e041f6a82db9b5a6ec2b71ab4"
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_manifest_v2.json")) as _f:
    PINNED = {k: v["sha256"] for k, v in json.load(_f)["downloads"].items()}
SOURCES = {"enwik8": "http://mattmahoney.net/dc/enwik8.zip", "enwik9": "http://mattmahoney.net/dc/enwik9.zip"}
for i in range(1, 5):
    SOURCES[f"c4_{i}"] = f"{HF}/allenai/c4/resolve/{C4_REV}/en/c4-train.{i:05d}-of-01024.json.gz"
for i in range(2, 5):
    SOURCES[f"py_{i}"] = f"{HF}/codeparrot/codeparrot-clean-train/resolve/{PY_REV}/file-{i:012d}.json.gz"
SOURCES["deb_index"] = f"{DEB}/dists/bookworm/main/binary-amd64/Packages.xz"

# large packages with compiled code and binary data; nothing from the projects inside the Silesia corpus (Mozilla, OpenOffice, Samba)
PACKAGES = """gcc-12 cpp-12 g++-12 libllvm15 libclang-cpp15 golang-1.19-go openjdk-17-jre-headless libicu72 python3.11-minimal libpython3.11
postgresql-15 mariadb-server-core libgtk-3-0 libqt5gui5 libqt5core5a libqt5widgets5 fonts-dejavu-core fonts-noto-core fonts-liberation2
locales-all qemu-system-x86 libnode108 gdb binutils-x86-64-linux-gnu libavcodec59 libx265-199 libopencv-core406 libopencv-imgproc406
docker.io libruby3.1 perl-base php8.2-cli nginx-common nginx bind9-libs libwebkit2gtk-4.1-0 libvtk9.1 gnuplot-nox r-base-core
ghc libgl1-mesa-dri texlive-binaries inkscape blender-data blender erlang-base clang-tools-15 valgrind""".split()
VAL_PACKAGES = ["rustc", "libstd-rust-1.63", "fonts-freefont-ttf"]
BIN_TARGET, BIN_PER_PACKAGE = 800 * MB, 60 * MB
C4_TARGET, PY_TARGET = 3000 * MB, 2200 * MB
N_SHARDS = 128
# one CodeParrot file of the first data set was flagged by Windows Defender; it is skipped
SKIP_SHA256 = {"22c32e7cb6ac4a842d06c35e1661d9cc5e551de15a5cb57e178a575a889142f3"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def manifest(root, update=None):
    p = os.path.join(root, "manifest.json")
    m = json.load(open(p)) if os.path.exists(p) else {"downloads": {}}
    if update:
        m["downloads"].update(update)
        with open(p, "w") as f:
            json.dump(m, f, indent=1, sort_keys=True)
    return m


def curl(url, path):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print("downloading", url, flush=True)
    subprocess.run(["curl", "--fail", "-L", "--retry", "8", "--retry-delay", "5", "-C", "-", "-sS", "-o", path + ".part", url], check=True)
    os.replace(path + ".part", path)


def raw_path(root, name):
    return os.path.join(root, "raw", name, os.path.basename(SOURCES[name]))


def deb_index(root):
    out = {}
    with lzma.open(raw_path(root, "deb_index"), "rt", encoding="utf-8") as f:
        for block in f.read().split("\n\n"):
            d = dict(l.split(": ", 1) for l in block.split("\n") if ": " in l and not l.startswith(" "))
            if "Package" in d:
                out[d["Package"]] = (d["Filename"], int(d["Size"]), d["SHA256"])
    return out


def download(root):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(lambda n: curl(SOURCES[n], raw_path(root, n)), SOURCES))
    for n, u in SOURCES.items():
        digest = sha256(raw_path(root, n))
        if digest != PINNED[n]:
            sys.exit(f"{raw_path(root, n)}: SHA-256 {digest} differs from the recorded {PINNED[n]}")
        manifest(root, {n: {"url": u, "bytes": os.path.getsize(raw_path(root, n)), "sha256": digest}})
    idx = deb_index(root)
    missing = [p for p in PACKAGES + VAL_PACKAGES if p not in idx]
    if missing:
        print("not in the index, skipped:", " ".join(missing))
    total = sum(idx[p][1] for p in PACKAGES + VAL_PACKAGES if p in idx)
    print(f"{len(PACKAGES) + len(VAL_PACKAGES) - len(missing)} Debian packages, {total / MB:.0f} MB", flush=True)

    def one(p):
        fn, size, digest = idx[p]
        path = os.path.join(root, "raw", "deb", os.path.basename(fn))
        curl(f"{DEB}/{fn}", path)
        assert os.path.getsize(path) == size and sha256(path) == digest, f"checksum mismatch: {path}"
        return p, {"url": f"{DEB}/{fn}", "bytes": size, "sha256": digest}

    with ThreadPoolExecutor(4) as ex:
        got = dict(ex.map(one, [p for p in PACKAGES + VAL_PACKAGES if p in idx]))
    manifest(root, {"deb:" + k: v for k, v in got.items()})
    print("download complete", flush=True)


def jsonl_gz(path, field):
    with gzip.open(path, "rb") as f:
        for ln in f:
            yield json.loads(ln)[field]


def entropy(b):
    n = len(b)
    return -sum(c / n * math.log2(c / n) for c in (b.count(i) for i in range(256)) if c)


def deb_files(path):
    """Yield the contents of the regular files of a .deb (an ar archive holding data.tar.xz), without writing them out."""
    with open(path, "rb") as f:
        assert f.read(8) == b"!<arch>\n"
        while True:
            h = f.read(60)
            if len(h) < 60:
                return
            name, size = h[:16].decode().strip().rstrip("/"), int(h[48:58])
            if name.startswith("data.tar"):
                blob = f.read(size)
                break
            f.seek(size + (size & 1), 1)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as t:
        for m in t:
            if m.isfile() and m.size >= 2000:
                yield t.extractfile(m).read(min(m.size, 16 * MB))


def bin_pieces(path, budget):
    used = 0
    for b in deb_files(path):
        # skip content that is already compressed (gzip, xz, zstd, png, zip ...): there is nothing to learn from it
        if b[:2] in (b"\x1f\x8b", b"PK") or b[:4] in (b"\x89PNG", b"\xfd7zX", b"\x28\xb5\x2f\xfd") or entropy(b[len(b) // 3:][:65536]) > 7.3:
            continue
        for i in range(0, len(b), MB):
            piece = b[i:i + MB]
            if len(piece) >= 2000:
                yield piece
                used += len(piece)
                if used >= budget:
                    return


def log_uniform(rng, lo, hi):
    return int(math.exp(rng.uniform(math.log(lo), math.log(hi))))


class Shards:
    def __init__(self, root, rng, only=None):
        self.only = set(range(N_SHARDS)) if only is None else set(only)
        self.d = os.path.join(root, "shards")
        os.makedirs(self.d, exist_ok=True)
        self.rng = rng
        self.buf = [bytearray() for _ in range(N_SHARDS)]
        self.lens = [[] for _ in range(N_SHARDS)]
        self.total = {}
        for i in self.only:
            open(self.path(i, "bytes"), "wb").close()
            if os.path.exists(self.path(i, "feats")):
                os.remove(self.path(i, "feats"))

    def path(self, i, ext):
        return os.path.join(self.d, f"train_{i:03d}.{ext}")

    def put(self, source, piece, lo=0, hi=N_SHARDS):
        i = self.rng.randrange(lo, hi)
        self.buf[i] += piece
        self.lens[i].append(len(piece))
        self.total[source] = self.total.get(source, 0) + len(piece)
        if len(self.buf[i]) >= 4 * MB:
            self.flush(i)

    def flush(self, i):
        if i in self.only:
            with open(self.path(i, "bytes"), "ab") as f:
                f.write(self.buf[i])
        self.buf[i] = bytearray()

    def close(self):
        for i in self.only:
            self.flush(i)
            off, starts = 0, []
            for n in self.lens[i]:
                starts.append(off)
                off += n
            starts.append(off)
            assert os.path.getsize(self.path(i, "bytes")) == off, self.path(i, "bytes")
            with open(self.path(i, "docs"), "wb") as f:
                f.write(struct.pack(f"<{len(starts)}Q", *starts))


def pack(root, only=None):
    rng = random.Random(20261223)
    sh = Shards(root, rng, only)

    def wiki(data):
        i = 0
        while i < len(data):
            n = log_uniform(rng, 16_000, 1_000_000)
            piece = data[i:i + n]
            i += n
            sh.put("wiki", piece, 0, N_SHARDS // 2)   # once in each half of the training run
            sh.put("wiki", piece, N_SHARDS // 2, N_SHARDS)

    with zipfile.ZipFile(raw_path(root, "enwik8")) as z:
        wiki(z.read("enwik8")[:90 * MB])              # 90M-100M are the validation and test bytes
    with zipfile.ZipFile(raw_path(root, "enwik9")) as z, z.open("enwik9") as f:
        left = 100 * MB                               # enwik9 starts with enwik8: skip all of it
        while left:
            left -= len(f.read(min(left, 1 << 22)))
        for _ in range(9):
            wiki(f.read(100 * MB))
    print("wiki", sh.total.get("wiki", 0) // MB, "MB", flush=True)

    cur, size, target = [], 0, log_uniform(rng, 4_000, 128_000)
    for k in range(1, 5):
        for t in jsonl_gz(raw_path(root, f"c4_{k}"), "text"):
            if sh.total.get("web", 0) >= C4_TARGET:
                break
            u = t.encode("utf-8", "replace") + b"\n\n"
            cur.append(u)
            size += len(u)
            if size >= target:
                sh.put("web", b"".join(cur))
                cur, size, target = [], 0, log_uniform(rng, 4_000, 128_000)
        print("web", sh.total.get("web", 0) // MB, "MB", flush=True)

    for k in range(2, 5):
        for t in jsonl_gz(raw_path(root, f"py_{k}"), "content"):
            if sh.total.get("python", 0) >= PY_TARGET:
                break
            b = t.encode("utf-8", "replace")[:MB]
            if len(b) < 200 or hashlib.sha256(b).hexdigest() in SKIP_SHA256:
                continue
            sh.put("python", b)
        print("python", sh.total.get("python", 0) // MB, "MB", flush=True)

    idx = deb_index(root)
    names = [p for p in PACKAGES if p in idx]
    rng.shuffle(names)
    for p in names:
        left = BIN_TARGET - sh.total.get("binary", 0)
        if left <= 0:
            break
        for piece in bin_pieces(os.path.join(root, "raw", "deb", os.path.basename(idx[p][0])), min(left, BIN_PER_PACKAGE)):
            sh.put("binary", piece)
        print("binary", sh.total.get("binary", 0) // MB, "MB after", p, flush=True)
    sh.close()

    vd = os.path.join(root, "val_bin")
    os.makedirs(vd, exist_ok=True)
    n = 0
    for p in VAL_PACKAGES:
        if p not in idx:
            continue
        for j, piece in enumerate(bin_pieces(os.path.join(root, "raw", "deb", os.path.basename(idx[p][0])), 3 * MB)):
            if j % 3 == 0 and len(piece) >= 30_000 and n < 30:
                with open(os.path.join(vd, f"bin_val_{n:02d}.bin"), "wb") as f:
                    f.write(piece[:100_000])
                n += 1
    m = manifest(root)
    m["mix_bytes"] = sh.total
    with open(os.path.join(root, "manifest.json"), "w") as f:
        json.dump(m, f, indent=1, sort_keys=True)
    print("mix", {k: v // MB for k, v in sh.total.items()}, "total", sum(sh.total.values()) // MB, "MB;", n, "binary validation files", flush=True)


if __name__ == "__main__":
    if sys.argv[2] == "download":
        download(sys.argv[1])
    else:
        pack(sys.argv[1], [int(x) for x in sys.argv[3:]] or None)
