---
venue: ICRA
year: 2023
repo: jsford64__jiffy-compression
url: https://github.com/jsford64/jiffy-compression
commit: 11b1962
paper: Lossless SIMD Compression of LiDAR Range and Attribute Scan Sequences
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/benchmark.py
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: bundled (data/os0-128.npz, 50 Ouster OS0-128 frames, 72 MB)
demo: upstream round-trip test + encode/decode example + per-scan-type lossless benchmark vs zstd/zlib on the bundled OS0-128 sequence
run_command: docker build -t osrr/jsford64__jiffy-compression:demo . && docker run --rm -e NVIDIA_VISIBLE_DEVICES=void osrr/jsford64__jiffy-compression:demo
result: success
result_detail: "tests/test.py Success!; 7-type stream 104.9 MB -> 22.6 MB (4.64x) bit-exact; jiffy beats zstd-19 on 5/7 scan types; cm-precision range 6.91x at 535 scans/s (70 M pts/s) vs paper 6x at 500+ scans/s"
fixes: pin Python 3.10 (dataclass mutable defaults fail on 3.11+); pin path<17 (Path.abspath removed, broke tests/test.py); numpy<2
image_size: 775 MB
build_minutes: 1
work_minutes: 25
date: "2026-12-12"
---

## Summary

jiffyCodec is a pure-Python (numpy + SIMD FastPFor via `pyfastpfor` + zstandard) lossless codec for
LiDAR range/attribute scan sequences. It was containerized on `python:3.10-slim-bookworm`; the default
`docker run` runs the upstream round-trip test, the encode example, a headless decode check and a
compression/speed benchmark on the bundled Ouster OS0-128 sequence. Everything passes, decoding is
bit-exact, and centimetre-precision range compression (6.91x at 535 scans/s on one core) matches the
paper abstract's "6x compression of centimeter-precision range scans at 500+ scans per second".

## Repository

- `src/jiffyCodec.py`: the whole codec (Stream/StreamWriter/StreamReader, Scan, pipeline stages, P4/Zstd back-ends).
- `examples/`: `dataset_reader.py` (Ouster `.npz` reader), `encode_to_file.py`, `decode_from_file.py` (matplotlib GUI).
- `tests/test.py`: encode 50 frames x 7 scan types into a bytes stream, decode, compare.
- `data/os0-128.npz`: bundled 50-frame Ouster OS0-128 sample (72 MB).
- No Dockerfile, no ROS, no GPU code, no training.

## Steps

1. Read README, `pyproject.toml`, examples and test. Dependencies: numpy, zstandard, pyfastpfor (x86_64), plus `path` and matplotlib for the examples. README says Python 3.10; `jiffyCodec.py` uses `codecState: CodecState = CodecState()` dataclass defaults, which Python >= 3.11 rejects, so the image is pinned to Python 3.10.
2. Wrote `Dockerfile` (python:3.10-slim-bookworm, `numpy<2`, zstandard, pyfastpfor 1.5.0 (cp310 manylinux wheel), path, matplotlib; `pip install .` of the checkout), `docker/run_demo.sh` and `docker/benchmark.py`. Build took about 1 minute.
3. First run: everything passed except the upstream test:
   ```
   File "/jiffy/tests/test.py", line 4, in <module>
     sys.path.append(str(path.Path(__file__).abspath().parent.parent)+'/examples')
   AttributeError: 'Path' object has no attribute 'abspath'
   ```
   `path` 17 removed `Path.abspath()`. Pinned `path<17` (16.16.0 only gives a DeprecationWarning). Rebuilt; `tests/test.py` prints `Success!`.
4. Added a centimetre-precision range run to the benchmark to check the abstract's headline claim. Full demo `[demo] RESULT: PASS`.

## Result

On an i7-11700KF, single-threaded:

```
[demo] ===== 1/4 upstream tests/test.py ... =====
Success!
[demo] ===== 2/4 examples/encode_to_file.py (precision 5 mm for ranges, group of 10) =====
104.858 MB -> 21.194 MB (4.95x)
[demo] ===== 3/4 decode the .jiffy file headlessly ... =====
[demo] header: {'magic': b'JFFY', 'version': 3, 'shape': (128, 1024), 'scansPerFrame': 7, 'framesPerGroup': 10, 'framePrecisions': [5, 5, 1, 1, 1, 1, 1]}
[demo] decoded 50 frames; max abs error per scan type: [2.016, 2.016, 0.0, 0.0, 0.0, 0.0, 0.0] (allowed [2.5, 2.5, 0.5, 0.5, 0.5, 0.5, 0.5])

[demo] ===== 4/4 per-scan-type lossless benchmark vs zstd/zlib =====
[bench] dataset /jiffy/data/os0-128.npz: 50 frames, scan shape (128, 1024)
scan type       dtype   raw MB   jiffy  zstd-3 zstd-19  zlib-9  enc fps  dec fps  lossless
------------------------------------------------------------------------------------------
range          uint32    26.21    4.61    2.85    3.70    2.99    397.9    708.3  OK
range2         uint32    26.21   48.48   33.98   37.26   31.12   1719.1   3476.4  OK
signal         uint16    13.11    2.36    2.04    2.27    2.06    494.5    637.7  OK
signal2        uint16    13.11   40.11   27.11   33.86   29.13   1798.6   3452.2  OK
reflectivity    uint8     6.55    2.07    2.00    2.13    2.06    577.5    792.9  OK
reflectivity2   uint8     6.55   23.13   18.98   23.78   20.46   1799.3   3828.8  OK
nearIR         uint16    13.11    1.86    1.39    1.48    1.38    498.0    634.9  OK
[bench] all 7 types, adaptive I/P, group=10: 104.86 MB -> 22.58 MB (4.64x), encode 88.3 fps, decode 147.7 fps, lossless=OK
[bench] all 7 types, I-scans only, group=1: 104.86 MB -> 23.58 MB (4.45x), encode 113.1 fps, decode 164.5 fps, lossless=OK
[bench] range, cm precision (precision=10 mm): 6.91x, encode 534.8 scans/s (70.1 M points/s), decode 770.6 scans/s, max err 5 mm (<=5: OK)
[bench] PASS

[demo] RESULT: PASS
```

Jiffy compresses better than zstd -19 on 5 of 7 scan types; on the 8-bit reflectivity scans zstd -19 is slightly better (2.13x vs 2.07x, 23.78x vs 23.13x).
The temporal (adaptive I/P) mode gives 4.64x vs 4.45x for I-scans only on this 50-frame sequence.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/jsford64__jiffy-compression.git
cd jsford64__jiffy-compression
docker build --progress=plain -t osrr/jsford64__jiffy-compression:demo .
docker run --rm -e NVIDIA_VISIBLE_DEVICES=void osrr/jsford64__jiffy-compression:demo
# benchmark on another Ouster .npz in the same format:
docker run --rm -v <data>/my.npz:/data/my.npz osrr/jsford64__jiffy-compression:demo python3 docker/benchmark.py /data/my.npz
```

`NVIDIA_VISIBLE_DEVICES=void` only matters on hosts whose default Docker runtime is nvidia; the image is CPU-only.

## Limitations / notes

- The paper's benchmarks (autonomous driving, infrastructure, drone, handheld datasets, and comparisons
  against other LiDAR codecs) are not in the repo; only the bundled 50-frame OS0-128 sample was used. The baselines
  here are general-purpose zstd/zlib applied per scan, not the paper's codec set.
- Speeds depend on the CPU; numbers above are single-threaded on an i7-11700KF.
- pyfastpfor is x86_64 only in this image; macOS/ARM need the author's fork (see README).
- `examples/decode_from_file.py` opens matplotlib windows; the demo replaces it with a headless decode check.
- The upstream `tests/test.py` and examples emit `DeprecationWarning: .abspath is deprecated` with path 16.x (harmless).
