#!/usr/bin/env bash
# One-time server setup: FMRG clone (pinned), its conda env, FlowMap LoRAs, extra deps.
#   bash scripts/setup_server.sh
# Requires: conda, a HF token with FLUX.1-dev license accepted (huggingface-cli login).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FMRG_DIR="${FMRG_ROOT:-$ROOT/third_party/fmrg}"
FMRG_COMMIT="be485ba40f1d1c163b95ad61112aca6baa13ed22"

mkdir -p "$(dirname "$FMRG_DIR")"
if [ ! -d "$FMRG_DIR/.git" ]; then
  git clone https://github.com/jrrhuang/fmrg.git "$FMRG_DIR"
fi
git -C "$FMRG_DIR" fetch --all --quiet || true
git -C "$FMRG_DIR" checkout "$FMRG_COMMIT"

cd "$FMRG_DIR"
if ! conda env list | grep -qE "^fmrg_env\s"; then
  bash install.sh
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fmrg_env
bash checkpoints_download.sh          # 256 + 512 FlowMap LoRAs, FLUX.1-dev, reward models

cd "$ROOT"
pip install -r requirements-server.txt
pip install -e .
python -c "import martini_flux, torch; print('martini_flux ok, cuda =', torch.cuda.is_available())"
echo "FMRG at $FMRG_DIR (commit $(git -C "$FMRG_DIR" rev-parse HEAD))"
echo "export FMRG_ROOT=$FMRG_DIR ; export FMRG_LORA_PATH=$FMRG_DIR/checkpoints/flux-flowmap-lora-512"
