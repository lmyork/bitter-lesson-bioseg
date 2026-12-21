#!/usr/bin/env bash
# Archive the open-weight models at pinned revisions (design §4.5, §7.5): the two references and the open-weight
# earliest model (Qwen-Image-Edit). Needs the `hf` command (`pip install -U "huggingface_hub[cli]"`), the author's
# Hugging Face login (`hf auth login`) and acceptance of each licence on its model page. Diffusers files only
# (~54 GB for the two references, ~58 GB for Qwen-Image-Edit; set SKIP_QWEN=1 to leave it out). The resolved commit of each repository is written to
# reproduce/weights.lock so a later run can fetch exactly the same files.
set -euo pipefail
command -v hf >/dev/null || { echo "install the hf command: pip install -U \"huggingface_hub[cli]\""; exit 1; }
DEST="${WEIGHTS_DIR:-$HOME/model-weights}"
mkdir -p "$DEST"
LOCK="$(dirname "$0")/weights.lock"
: > "$LOCK.tmp"
fetch () {  # repo, include patterns...
  local repo="$1"; shift
  local rev
  rev=$(hf models info "$repo" --format json 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])' \
        || curl -s "https://huggingface.co/api/models/$repo" | python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])')
  hf download "$repo" --revision "$rev" --local-dir "$DEST/$repo" "$@"
  echo "$repo $rev" >> "$LOCK.tmp"
}
fetch black-forest-labs/flux-3-image-klein --include "transformer/*" "text_encoder/*" "vae/*" "tokenizer/*" "scheduler/*" "*.json" "*.md"
fetch black-forest-labs/FLUX.1-Kontext-dev --include "transformer/*" "text_encoder/*" "text_encoder_2/*" "vae/*" "tokenizer/*" "tokenizer_2/*" "scheduler/*" "*.json" "*.md"
if [ "${SKIP_QWEN:-0}" != "1" ]; then
  fetch Qwen/Qwen-Image-Edit --include "transformer/*" "text_encoder/*" "vae/*" "tokenizer/*" "processor/*" "scheduler/*" "*.json" "*.md"
fi
mv "$LOCK.tmp" "$LOCK"
echo "weights in $DEST; revisions in $LOCK"
