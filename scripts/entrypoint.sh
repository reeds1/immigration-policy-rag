#!/bin/sh
# Container entrypoint: fetch data if needed -> make sure Qdrant is loaded -> serve.
set -e
cd /app

python -m scripts.fetch_data
python -m scripts.apply_status_overrides   # hand-curated statuses from the repo
python -m scripts.ensure_qdrant            # also syncs statuses into Qdrant

exec streamlit run app.py --server.address 0.0.0.0 --server.port "${PORT:-8000}" \
  --server.headless true --browser.gatherUsageStats false
