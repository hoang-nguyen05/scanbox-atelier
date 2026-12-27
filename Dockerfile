FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SCANBOX_PREFER_ONNX=1 \
    SCANBOX_LOW_MEM=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    PORT=7860 \
    HOME=/tmp

RUN apt-get update \
    && apt-get install -y --no-install-recommends nginx libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-cloud.txt /app/requirements-cloud.txt
RUN pip install --no-cache-dir -r /app/requirements-cloud.txt

# Copy app source & lightweight ONNX model (no PyTorch / no heavy .pt needed)
COPY parcel_app /app/parcel_app
COPY mobile_app /app/mobile_app
COPY docker /app/docker
COPY test_irl/demo_pic.jpg /app/test_irl/demo_pic.jpg
COPY test_irl/p1.jpg /app/test_irl/p1.jpg
COPY test_irl/A4_test.jpg /app/test_irl/A4_test.jpg

# Ensure writable directories for non-root Hugging Face Spaces UID 1000
RUN mkdir -p /app/parcel_app/thumbs /tmp/nginx_body /tmp/nginx_proxy /tmp/nginx_fastcgi /tmp/nginx_uwsgi /tmp/nginx_scgi \
    && chmod -R 777 /app/parcel_app /tmp \
    && sed -i 's/\r$//' /app/docker/entrypoint.sh \
    && chmod +x /app/docker/entrypoint.sh

EXPOSE 7860

CMD ["/app/docker/entrypoint.sh"]
