#!/bin/sh
# Create and manage the GPU VM on Google Cloud (run on your laptop, needs gcloud).
#
#   sh deploy/gcp.sh create     # static IP + firewall rule + Spot GPU VM
#   sh deploy/gcp.sh ssh        # then run deploy/vm_setup.sh on the VM
#   sh deploy/gcp.sh ip         # the public endpoint: http://<ip>/
#   sh deploy/gcp.sh stop       # stop paying for the GPU (disk + static IP still billed)
#   sh deploy/gcp.sh start
#   sh deploy/gcp.sh delete     # VM + IP + firewall rule
#
# Settings (env vars): ZONE (us-central1-a), NAME (immigration-rag), GPU (t4 | l4),
# SPOT (1 = Spot VM, ~60-70% cheaper, may be stopped by Google; 0 = on-demand).
# Needs GPU quota in the region (IAM & Admin -> Quotas: "GPUs (all regions)" and the per-region T4/L4 quota).
set -e
ZONE="${ZONE:-us-central1-a}"
REGION="${ZONE%-*}"
NAME="${NAME:-immigration-rag}"
GPU="${GPU:-t4}"
SPOT="${SPOT:-1}"
TAG=rag-web

case "$GPU" in
  t4) MACHINE=n1-standard-4; ACCEL="--accelerator=type=nvidia-tesla-t4,count=1" ;;
  l4) MACHINE=g2-standard-4; ACCEL="" ;;   # g2 machines come with one L4
  *) echo "GPU must be t4 or l4" >&2; exit 1 ;;
esac
if [ "$SPOT" = 1 ]; then
  PROVISION="--provisioning-model=SPOT --instance-termination-action=STOP"
else
  PROVISION=""
fi

case "$1" in
  create)
    gcloud compute addresses describe "$NAME-ip" --region "$REGION" >/dev/null 2>&1 || \
      gcloud compute addresses create "$NAME-ip" --region "$REGION"
    gcloud compute firewall-rules describe "$NAME-http" >/dev/null 2>&1 || \
      gcloud compute firewall-rules create "$NAME-http" --allow tcp:80 --target-tags "$TAG" \
        --description "web UI of the immigration RAG"
    # shellcheck disable=SC2086
    gcloud compute instances create "$NAME" --zone "$ZONE" \
      --machine-type "$MACHINE" $ACCEL $PROVISION \
      --maintenance-policy TERMINATE \
      --image-family ubuntu-2204-lts --image-project ubuntu-os-cloud \
      --boot-disk-size 100GB --boot-disk-type pd-balanced \
      --address "$NAME-ip" --tags "$TAG"
    echo "VM created. Next: sh deploy/gcp.sh ssh, then follow deploy/vm_setup.sh"
    ;;
  ssh)    gcloud compute ssh "$NAME" --zone "$ZONE" ;;
  ip)     gcloud compute addresses describe "$NAME-ip" --region "$REGION" --format 'value(address)' ;;
  stop)   gcloud compute instances stop "$NAME" --zone "$ZONE" ;;
  start)  gcloud compute instances start "$NAME" --zone "$ZONE" ;;
  delete)
    gcloud compute instances delete "$NAME" --zone "$ZONE"
    gcloud compute addresses delete "$NAME-ip" --region "$REGION"
    gcloud compute firewall-rules delete "$NAME-http"
    ;;
  *) sed -n '2,15p' "$0"; exit 1 ;;
esac
