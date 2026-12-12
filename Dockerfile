# jiffyCodec (ICRA 2023, "Lossless SIMD Compression of LiDAR Range and Attribute Scan Sequences")
# CPU-only Python package: numpy + zstandard + pyfastpfor (SIMD FastPFor, built from source).
#
# Build:   docker build --progress=plain -t osrr/jsford64__jiffy-compression:demo .
#
# Run the headless demo (upstream round-trip test, encode example, decode check,
# per-scan-type compression benchmark vs. zstd/zlib baselines). Ends with
# "[demo] RESULT: PASS" or "[demo] RESULT: FAIL":
#          docker run --rm --name osrr_jiffy -e NVIDIA_VISIBLE_DEVICES=void \
#              osrr/jsford64__jiffy-compression:demo
#
# Other entry points:
#          docker run --rm ... osrr/jsford64__jiffy-compression:demo python3 tests/test.py
#          docker run --rm ... osrr/jsford64__jiffy-compression:demo \
#              bash -c "cd /tmp && python3 /jiffy/examples/encode_to_file.py /jiffy/data/os0-128.npz"
#          docker run --rm -v /path/to/my.npz:/data/my.npz ... osrr/jsford64__jiffy-compression:demo \
#              python3 docker/benchmark.py /data/my.npz
#
# Python 3.10 is required: the codec uses dataclass instances as field defaults,
# which Python >= 3.11 rejects ("mutable default ... is not allowed").

FROM python:3.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# numpy<2 for the 2023-era code; pyfastpfor (SIMD FastPFor) has a cp310 x86_64 wheel.
# path<17: tests/ and examples/ call path.Path.abspath(), removed in path 17.
RUN pip install "numpy<2" zstandard pybind11 && pip install pyfastpfor \
    && pip install "path<17" matplotlib

COPY . /jiffy
WORKDIR /jiffy
# Install the codec from this checkout (pyproject.toml, src/ layout).
RUN pip install --no-deps . && python3 -c "import jiffyCodec, pyfastpfor; print('jiffyCodec', jiffyCodec.VERSION)"

CMD ["bash", "/jiffy/docker/run_demo.sh"]
