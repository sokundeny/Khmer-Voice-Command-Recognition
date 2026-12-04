#!/usr/bin/env bash
# Server setup for the web demo (Ubuntu). Safe to run again after updates.
#
# Run from the repository root on the server:
#   bash deploy/setup.sh
#
# Needs the files git does not track: models/*.joblib, data/raw/ and
# data/processed/ (copy them from a machine that trained the models).
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$APP_DIR"

for path in models/svm_lda3.joblib models/vqc_model_lda3_qng_fidelity.joblib models/reducer.joblib data/raw data/processed; do
  [ -e "$path" ] || { echo "Missing $path: copy it to the server first." >&2; exit 1; }
done

# 2 GB swap, so a memory spike (first start, qiskit imports) is not fatal.
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile >/dev/null
  sudo swapon /swapfile
  grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

sudo apt-get update -qq
sudo apt-get install -y -qq caddy python3-venv libsndfile1

# uv from PyPI, in its own small environment.
if [ ! -x "$HOME/.uvtool/bin/uv" ]; then
  python3 -m venv "$HOME/.uvtool"
  "$HOME/.uvtool/bin/pip" install --quiet uv
fi
"$HOME/.uvtool/bin/uv" sync --frozen

sudo cp deploy/khmer-voice.service /etc/systemd/system/khmer-voice.service
sudo sed -i "s#/home/ubuntu/Khmer-Voice-Command-Recognition#$APP_DIR#g; s#^User=ubuntu#User=$USER#" \
  /etc/systemd/system/khmer-voice.service
sudo cp deploy/Caddyfile /etc/caddy/Caddyfile

sudo systemctl daemon-reload
sudo systemctl enable --quiet khmer-voice caddy
sudo systemctl restart khmer-voice
sudo systemctl reload caddy 2>/dev/null || sudo systemctl restart caddy

echo "Started. Logs: journalctl -u khmer-voice -f"
