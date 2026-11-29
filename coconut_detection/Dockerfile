# syntax=docker/dockerfile:1.7

ARG PYTHON_VERSION=3.11

FROM python:${PYTHON_VERSION}-slim AS builder
ARG WITH_DEEPFOREST=0
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
RUN python -m venv /opt/venv
COPY requirements-docker.txt /tmp/
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.1 torchvision==0.19.1 \
 && pip install -r /tmp/requirements-docker.txt \
 && if [ "$WITH_DEEPFOREST" = "1" ]; then pip install deepforest==2.1.0 transformers==4.55.4 pytorch-lightning==2.6.6; fi \
 && pip uninstall -y opencv-python \
 && pip install --force-reinstall --no-deps opencv-python-headless \
 && find /opt/venv -name "__pycache__" -type d -prune -exec rm -rf {} + \
 && find /opt/venv -name "tests" -path "*site-packages/*" -type d -prune -exec rm -rf {} +

FROM python:${PYTHON_VERSION}-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 1000 app
COPY --from=builder /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    CUDA_VISIBLE_DEVICES=-1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics MPLCONFIGDIR=/tmp/matplotlib
WORKDIR /app
COPY --chown=app:app . .
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/', timeout=4)" || exit 1
ENTRYPOINT ["python", "detection/scripts/web_demo.py", "--host", "0.0.0.0", "--port", "8000"]
CMD ["--config", "detection/configs/deployment/video_v6_yolo.yaml", "--videos", "/data/videos"]
