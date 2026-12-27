#!/bin/sh
set -eu

PORT="${PORT:-7860}"
SCANBOX_PIN="${SCANBOX_PIN:-2468}"
export SCANBOX_PREFER_ONNX=1

# Render nginx config with runtime PORT (7860 on Hugging Face Spaces, $PORT on Render/Railway)
sed "s/__PORT__/${PORT}/g" /app/docker/nginx.conf > /tmp/nginx.conf

# Start Mobile PWA backend on 127.0.0.1:8600
LAZY_FLAG=""
if [ "${SCANBOX_LAZY_MODEL:-1}" = "1" ]; then
  LAZY_FLAG="--lazy-model"
fi
if [ -n "${SCANBOX_NO_PIN:-}" ]; then
  python -u /app/mobile_app/server.py --host 127.0.0.1 --port 8600 --no-pin --no-browser $LAZY_FLAG &
else
  python -u /app/mobile_app/server.py --host 127.0.0.1 --port 8600 --pin "${SCANBOX_PIN}" --no-browser $LAZY_FLAG &
fi
MOB_PID=$!

# Start ScanBox Atelier PC Streamlit on 127.0.0.1:8501
cd /app/parcel_app
python -m streamlit run app.py \
  --server.address 127.0.0.1 \
  --server.port 8501 \
  --server.headless true \
  --server.enableCORS false \
  --server.enableXsrfProtection false \
  --browser.gatherUsageStats false &
ST_PID=$!

# Start nginx reverse proxy in foreground
nginx -c /tmp/nginx.conf -g "daemon off;" &
NGINX_PID=$!

trap 'kill -TERM $NGINX_PID $ST_PID $MOB_PID 2>/dev/null || true' TERM INT

# Exit if any critical process dies
while kill -0 "$NGINX_PID" 2>/dev/null && kill -0 "$ST_PID" 2>/dev/null && kill -0 "$MOB_PID" 2>/dev/null; do
  sleep 2
done

kill -TERM "$NGINX_PID" "$ST_PID" "$MOB_PID" 2>/dev/null || true
wait || true
exit 1
