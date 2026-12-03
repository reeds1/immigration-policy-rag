#!/bin/sh
# One-time setup on the GCP VM (Ubuntu 22.04). Safe to re-run; each step is skipped if done.
#
#   curl -fsSL https://raw.githubusercontent.com/reeds1/immigration-policy-rag/main/deploy/vm_setup.sh -o vm_setup.sh
#   sh vm_setup.sh
#
# 1. NVIDIA driver (Google's installer; the VM reboots - SSH in again and re-run this script)
# 2. Docker + compose plugin + NVIDIA container toolkit
# 3. clone the repo, create .env (APP_PORT=80), start everything with docker compose
#    (the app container downloads the data snapshot from GitHub Releases on first start)
# Containers use restart: unless-stopped, so after a Spot stop + start they come back by themselves.
set -e
REPO="${REPO:-https://github.com/reeds1/immigration-policy-rag.git}"
DIR="${DIR:-$HOME/immigration-policy-rag}"

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
  echo "== installing the NVIDIA driver (Google's cuda_installer); the VM may reboot, then re-run this script"
  curl -fsSL https://storage.googleapis.com/compute-gpu-installation-us/installer/latest/cuda_installer.pyz -o /tmp/cuda_installer.pyz
  sudo python3 /tmp/cuda_installer.pyz install_driver
  echo "driver step finished; if the VM did not reboot: sudo reboot, then run this script again"
  exit 0
fi
nvidia-smi --query-gpu=name,memory.total --format=csv

if ! command -v docker >/dev/null 2>&1; then
  echo "== installing Docker"
  sudo apt-get update
  sudo apt-get install -y docker.io docker-compose-v2 git
  sudo usermod -aG docker "$USER"
fi

if ! command -v nvidia-ctk >/dev/null 2>&1; then
  echo "== installing the NVIDIA container toolkit"
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
    sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  sudo apt-get update
  sudo apt-get install -y nvidia-container-toolkit
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
fi

[ -d "$DIR/.git" ] || git clone "$REPO" "$DIR"
cd "$DIR"
if [ ! -f .env ]; then
  cp .env.example .env
  sed -i 's/^APP_PORT=.*/APP_PORT=80/' .env
  echo "== created $DIR/.env (APP_PORT=80; data comes from the GitHub Release snapshot)"
fi

sudo docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
echo "== started. First start downloads data and models (~10-20 min). Follow with:"
echo "   sudo docker compose -f docker-compose.yml -f docker-compose.gpu.yml logs -f"
echo "   curl localhost/health"
