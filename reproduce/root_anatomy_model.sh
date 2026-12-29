#!/usr/bin/env bash
# Runs the trained root anatomy model of Qian et al. on the benchmark's images and scores it (CHANGELOG 99).
# Free; about ten minutes on a CPU. Needs uv, git and the prepared root anatomy images.
# Code: github.com/janetkok/Root-Segmentation-Beyond-Species-Boundaries. Weights: doi.org/10.5281/zenodo.17737703 (CC BY 4.0).
set -euo pipefail
cd "$(dirname "$0")/.."
W=${1:-reproduction/root_anatomy_model}
mkdir -p "$W/weights" "$W/maps"
[ -d "$W/repo" ] || git clone -q https://github.com/janetkok/Root-Segmentation-Beyond-Species-Boundaries.git "$W/repo"
git -C "$W/repo" checkout -q 07ced1a20bc44dfab0876ad14aac42a5ac53e55a
for m in binary multiclass; do
  [ -f "$W/weights/$m.pth" ] || curl -fsSL -o "$W/weights/$m.pth" "https://zenodo.org/api/records/17737703/files/$m.pth/content"
done
sha256sum -c - <<EOF
02660a17f29b25ab93a16dade30473b3518cfb462df93136455d843765731726  $W/weights/binary.pth
a9563950548d2a5d2bcee2e561420a34cc217e1d1637932c17619cfc1974cc24  $W/weights/multiclass.pth
EOF
if [ ! -d "$W/venv" ]; then
  uv venv -q --python 3.12 "$W/venv"
  uv pip install -q -p "$W/venv" torch torchvision numpy opencv-python-headless pillow tqdm \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
fi
.venv/bin/python - "$W" <<'EOF'
import sys
from pathlib import Path

import cv2
from bitter_lesson.study2.selector import load_selection
from bitter_lesson.study2.studies import get

w, a = Path(sys.argv[1]), get("anatomy")
cands = {c.image_id: c for c in a.candidates()}
for k in ("full", "crop"):
    (w / k).mkdir(exist_ok=True)
for q in load_selection()["studies"]["anatomy"]["sequence"][:10]:
    c = cands[q["image_id"]]
    (w / "full" / c.image_id).write_bytes(a.zip.read(c.src["image"]))
    cv2.imwrite(str(w / "crop" / c.image_id), a.load(c).image)
EOF
# the authors' test script writes display colours; this copy writes class numbers instead
sed "s#cv2.imwrite(os.path.join(args.out_dir, base + '.png'), .*#cv2.imwrite(os.path.join(args.out_dir, base + '.png'), pred)#" \
  "$W/repo/paint/test.py" > "$W/repo/paint/test_labels.py"
for k in full crop; do
  "$W/venv/bin/python" "$W/repo/binary/test.py" --weights "$W/weights/binary.pth" --input-dir "$W/$k" --out-dir "$W/binary_$k" --device cpu
  "$W/venv/bin/python" "$W/repo/paint/test_labels.py" --weights "$W/weights/multiclass.pth" --input-dir "$W/$k" \
    --binary-dir "$W/binary_$k" --out-dir "$W/maps/$k" --device cpu
done
.venv/bin/python -c "from bitter_lesson.study2 import published; print(published.anatomy_model('$W/maps').mean(numeric_only=True).round(3))"
