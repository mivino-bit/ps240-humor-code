#!/bin/sh
# Rerun every analysis behind the report, then rebuild its tables and figures.
# Usage, from the top of this folder (see README.md for what has to be in place first):
#   sh report-analysis/run_all.sh          (everything except the layer analysis)
#   sh report-analysis/run_all.sh layers   (also the layer analysis, which is slow)
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$HERE/../.venv/bin/python"
[ -x "$PY" ] || PY="${PYTHON:-python3}"   # no .venv next to this folder: use the Python on the PATH (or set PYTHON=...)
for s in paper_numbers yardsticks label_separation straight_line_rater gpt_runs dataset_checks blur_control calibration within_funny ridge_curve; do
  echo "=== $s"
  "$PY" "$HERE/$s.py"
done
if [ "$1" = "layers" ]; then
  echo "=== layerwise"
  "$PY" "$HERE/layerwise.py"
fi
echo "=== tables and figures"
"$PY" "$HERE/make_paper_tables.py"
"$PY" "$HERE/make_paper_figures.py"
echo "done"
