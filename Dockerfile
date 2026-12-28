# IR2 (IROS 2024): CPU-only inference with the released stage-2 policy.
#
# Build (from the repository root):
#   docker build -t ir2:demo .
# Short demo (one hybrid map, a few minutes on one core, ends with "[demo] RESULT: ..."):
#   docker run --rm ir2:demo
# Table II, row "stage 2, with map-surplus" (3 sets x 100 maps; resumable, 4 processes):
#   mkdir -p results && chmod 777 results
#   docker run --rm --cpus=4 --memory=24g -v "$PWD/results:/results" ir2:demo \
#     python docker/run_table2.py --out /results --jobs 4 --maps 100
#   docker run --rm -v "$PWD/results:/results" ir2:demo python docker/score.py /results
FROM python:3.8-slim-bookworm

# Versions of the README; the others are the newest ones of the same period that fit them.
RUN pip install --no-cache-dir torch==1.10.0+cpu -f https://download.pytorch.org/whl/cpu/torch_stable.html \
 && pip install --no-cache-dir numpy==1.23.5 scikit-image==0.19.3 scikit-learn==1.2.1 scipy==1.10.0 \
      matplotlib==3.6.3 pandas==1.5.3 imageio==2.25.0 numba==0.56.4 ray==1.10.0 protobuf==3.20.3 redis==3.5.3

RUN useradd --create-home --uid 1000 demo
WORKDIR /opt/ir2
COPY . /opt/ir2

ENV OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/home/demo/numba_cache
USER demo
# Compile the fast helpers once, so that every episode process loads them from the cache.
RUN python docker/fast_paths.py
CMD ["bash", "docker/run_demo.sh"]
