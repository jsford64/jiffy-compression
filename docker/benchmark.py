#!/usr/bin/env python3
"""Headless benchmark of jiffyCodec on an Ouster .npz dataset (default: bundled os0-128.npz).

For each scan type it encodes the whole sequence losslessly (precision=1, i.e. ranges
rounded to integer mm, attributes untouched), decodes it back, checks exact equality with
the quantized input, and reports the compression ratio and encode/decode frame rate next to
general-purpose baselines (zstd -3, zstd -19, zlib -9) applied per scan to the same
integer data. Also runs all 7 scan types in one stream (adaptive I/P, group of 10)
and with I-scans only (framesPerGroup=1) to show the effect of temporal prediction.
"""
import sys, time, zlib, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'examples'))
import numpy as np
import zstandard as zstd
import jiffyCodec as jf
from dataset_reader import DatasetReader

path = sys.argv[1] if len(sys.argv) > 1 else '/jiffy/data/os0-128.npz'
rdr = DatasetReader(path)
types = ['range', 'range2', 'signal', 'signal2', 'reflectivity', 'reflectivity2', 'nearIR']
print(f'[bench] dataset {path}: {rdr.numScans} frames, scan shape {rdr.scanShape}')

def quantized(t):
    out = []
    for s in rdr.getScans(t):
        out.append(np.round(s).astype(np.uint32) if s.dtype.kind == 'f' else s)
    return out

def jiffy_run(frames, fpg, precision):
    n = len(frames[0])
    st = jf.StreamWriter(b'', n, fpg, precision=precision)
    t0 = time.perf_counter()
    for f in frames:
        st.encode(list(f))
    tenc = time.perf_counter() - t0
    size = st.byteStream.size
    st.rewind()
    t0 = time.perf_counter()
    dec = list(st.decode())
    tdec = time.perf_counter() - t0
    ok = len(dec) == len(frames) and all(
        np.array_equal(np.asarray(a).astype(np.int64), np.asarray(b).astype(np.int64))
        for fd, fo in zip(dec, frames) for a, b in zip(fd, fo))
    return size, tenc, tdec, ok

allok = True
data = {t: quantized(t) for t in types}
nfr = rdr.numScans
hdr = f"{'scan type':<14}{'dtype':>7}{'raw MB':>9}{'jiffy':>8}{'zstd-3':>8}{'zstd-19':>8}{'zlib-9':>8}{'enc fps':>9}{'dec fps':>9}  lossless"
print(hdr); print('-' * len(hdr))
for t in types:
    scans = data[t]
    raw = sum(s.nbytes for s in scans)
    size, te, td, ok = jiffy_run([[s] for s in scans], 10, 1)
    allok &= ok
    z3 = sum(len(zstd.compress(s.tobytes(), 3)) for s in scans)
    z19 = sum(len(zstd.compress(s.tobytes(), 19)) for s in scans)
    zl = sum(len(zlib.compress(s.tobytes(), 9)) for s in scans)
    print(f"{t:<14}{str(scans[0].dtype):>7}{raw/1e6:>9.2f}{raw/size:>8.2f}{raw/z3:>8.2f}{raw/z19:>8.2f}{raw/zl:>8.2f}"
          f"{nfr/te:>9.1f}{nfr/td:>9.1f}  {'OK' if ok else 'MISMATCH'}")

frames = list(zip(*[data[t] for t in types]))
raw = sum(s.nbytes for f in frames for s in f)
for label, fpg in [('adaptive I/P, group=10', 10), ('I-scans only, group=1', 1)]:
    size, te, td, ok = jiffy_run(frames, fpg, 1)
    allok &= ok
    print(f"[bench] all 7 types, {label}: {raw/1e6:.2f} MB -> {size/1e6:.2f} MB ({raw/size:.2f}x), "
          f"encode {nfr/te:.1f} fps, decode {nfr/td:.1f} fps, lossless={'OK' if ok else 'MISMATCH'}")

# Paper abstract: "6x compression of centimeter-precision range scans at 500+ scans per second".
scans = data['range']
raw = sum(s.nbytes for s in scans)
st = jf.StreamWriter(b'', 1, 10, precision=10)
t0 = time.perf_counter()
for s in scans:
    st.encode([s])
te = time.perf_counter() - t0
size = st.byteStream.size
st.rewind()
t0 = time.perf_counter()
dec = [f[0] for f in st.decode()]
td = time.perf_counter() - t0
err = max(float(np.max(np.abs(a.astype(np.int64) - b.astype(np.int64)))) for a, b in zip(dec, scans))
ok = err <= 5
allok &= ok
npts = scans[0].size
print(f"[bench] range, cm precision (precision=10 mm): {raw/size:.2f}x, encode {nfr/te:.1f} scans/s "
      f"({nfr*npts/te/1e6:.1f} M points/s), decode {nfr/td:.1f} scans/s, max err {err:.0f} mm (<=5: {'OK' if ok else 'FAIL'})")

print(f"[bench] {'PASS' if allok else 'FAIL'}")
sys.exit(0 if allok else 1)
