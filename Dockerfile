FROM python:3.12-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PYTHON=/usr/local/bin/python DATA_DIR=/data WEIGHTS_DIR=/weights WORK_DIR=/work
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash g++ libgomp1 libzstd-dev ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN grep -v '^torch==' requirements.txt > /tmp/common.txt && python -m pip install -r /tmp/common.txt
ENTRYPOINT ["bash", "/app/run.sh"]
CMD ["--help"]

FROM base AS gpu
RUN python -m pip install -r requirements.txt
# Mount owners may have no passwd entry inside the container.
ENV HOME=/tmp TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor
COPY independent/ independent/
COPY neural/ neural/
COPY run.sh .

FROM base AS cpu-deps
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu' \
    && python -m pip check

FROM cpu-deps AS cpu
# Mount owners may have no passwd entry inside the container.
ENV HOME=/tmp TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor
COPY independent/ independent/
COPY neural/ neural/
COPY run.sh .
