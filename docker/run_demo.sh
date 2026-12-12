#!/usr/bin/env bash
# Headless jiffyCodec demo: upstream test + encode example + decode check + benchmark.
set -u
cd /jiffy
fail=0
step() { echo; echo "[demo] ===== $* ====="; }

step "1/4 upstream tests/test.py (encode 50 OS0-128 frames x 7 scan types into a bytes stream, decode, compare)"
python3 tests/test.py || { echo "[demo] tests/test.py FAILED"; fail=1; }

step "2/4 examples/encode_to_file.py (precision 5 mm for ranges, group of 10)"
work=$(mktemp -d); cd "$work"
python3 /jiffy/examples/encode_to_file.py /jiffy/data/os0-128.npz || { echo "[demo] encode_to_file FAILED"; fail=1; }
ls -l "$work"/os0-128.jiffy

step "3/4 decode the .jiffy file headlessly and check it against the source within precision/2"
python3 - "$work/os0-128.jiffy" <<'PY' || fail=1
import sys, numpy as np, jiffyCodec as jf
sys.path.insert(0, '/jiffy/examples')
from encode_to_file import get_frames
st = jf.StreamReader(byteStream=sys.argv[1])
h = st.readHeader()
print('[demo] header:', {k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in h.items()})
prec = [5, 5, 1, 1, 1, 1, 1]
n = 0; worst = [0.0]*7
for fd, fo in zip(st.decode(), get_frames('/jiffy/data/os0-128.npz')):
    for i, (a, b) in enumerate(zip(fd, fo)):
        worst[i] = max(worst[i], float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))))
    n += 1
st.close()
ok = n == 50 and all(w <= p/2 + 1e-6 for w, p in zip(worst, prec))
print(f'[demo] decoded {n} frames; max abs error per scan type: {[round(w,3) for w in worst]} (allowed {[p/2 for p in prec]})')
sys.exit(0 if ok else 1)
PY
cd /jiffy; rm -rf "$work"

step "4/4 per-scan-type lossless benchmark vs zstd/zlib"
python3 /jiffy/docker/benchmark.py || fail=1

echo
if [ $fail -eq 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; fi
exit $fail
