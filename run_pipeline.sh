#!/usr/bin/env bash
# Placenta diffusion MRI pipeline, end to end: sequence -> simulation -> reconstruction -> post-processing -> analysis.
# usage: ./run_pipeline.sh          (outputs in $OUT, default ~/pipeline_out; screenshots in ./figures)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUT:-$HOME/pipeline_out}"; mkdir -p "$OUT" "$HERE/figures"

# --- interpreters: the workshop environment's, or ~/tools (venv with pypulseq/ismrmrd, Julia env with KomaMRI) ---
PY="${PYTHON:-python3}"; [ -x "$HOME/tools/venv/bin/python" ] && PY="$HOME/tools/venv/bin/python"
JULIA_ENV="${JULIA_ENV:-}"
if [ -z "$JULIA_ENV" ]; then
  if [ -d "$HOME/tools/julia-env" ]; then JULIA_ENV="$HOME/tools/julia-env"; else JULIA_ENV="/opt/julia/env"; fi
fi
"$PY" - <<'PYEOF' || "$PY" -m pip install --quiet --user pypulseq ismrmrd nibabel scikit-image
import pypulseq, ismrmrd, nibabel, skimage  # noqa
PYEOF

# --- phantoms (organisers' material, else the public Zenodo record) ---
PHANTOMS="${PHANTOMS:-}"
if [ -z "$PHANTOMS" ]; then
  for c in "$HOME/material/data/phantoms" "$HERE/../material/data/phantoms" "$HOME/data/phantoms"; do
    [ -f "$c/ivs.phantom" ] && [ -f "$c/outer.phantom" ] && PHANTOMS="$c" && break
  done
fi
if [ -z "$PHANTOMS" ]; then
  PHANTOMS="$HOME/data/phantoms"; mkdir -p "$PHANTOMS"
  for f in ivs.phantom outer.phantom; do curl -L -o "$PHANTOMS/$f" "https://zenodo.org/records/24591782/files/$f?download=1"; done
fi
echo "phantoms: $PHANTOMS | julia env: $JULIA_ENV | python: $PY | out: $OUT"

t() { /usr/bin/env date +%s; }
S=$(t)
echo "== 1/5 sequence";        "$PY" "$HERE/day1/sequence/make_sequence.py" > "$OUT/sequence.log"
cp "$HERE/day1/sequence/sequence.seq" "$HERE/day1/sequence/bvals" "$HERE/day1/sequence/bvecs" "$OUT/"
echo "== 2/5 simulation (KomaMRI)"; julia --project="$JULIA_ENV" -t auto "$HERE/day2/simulation/simulate.jl" "$OUT/sequence.seq" "$PHANTOMS" "$OUT/raw.mrd" > "$OUT/simulation.log" 2>&1
echo "== 3/5 reconstruction";  "$PY" "$HERE/day2/reconstruction/recon_numpy.py" "$OUT/raw.mrd" "$OUT/sequence.seq" "$OUT/bvals" "$OUT/dwi_recon.nii.gz" > "$OUT/recon.log"
echo "== 4/5 post-processing"; "$PY" "$HERE/day3/postprocess.py" "$OUT/dwi_recon.nii.gz" "$OUT/dwi.nii.gz" > "$OUT/postprocess.log"
echo "== 5/5 analysis";        "$PY" "$HERE/day4/analyze.py" "$OUT/dwi.nii.gz" "$OUT/bvals" "$OUT" > "$OUT/analysis.log"
cp "$OUT/ivim_f.nii.gz" "$OUT/ivim_f.nii.gz" 2>/dev/null || true
echo "== figures";             "$PY" "$HERE/make_figures.py" "$OUT" "$HERE/figures" > "$OUT/figures.log"
echo "done in $(( $(t) - S )) s; outputs: $OUT/{sequence.seq,bvals,bvecs,raw.mrd,dwi.nii.gz,adc.nii.gz,metrics.json}"
