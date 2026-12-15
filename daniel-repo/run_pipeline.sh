#!/usr/bin/env bash
# Run the main experiment end to end: SigLIP 2 features -> ridge decoder -> evaluation.
# Pass "clip" as the first argument to also run the CLIP comparison.
set -euo pipefail
cd "$(dirname "$0")"

encoders=("siglip2")
if [[ "${1:-}" == "clip" ]]; then encoders+=("clip"); fi

for enc in "${encoders[@]}"; do
  python -m scripts.extract_features --encoder "$enc"
  python -m scripts.train_decoder --encoder "$enc"
done
python -m scripts.evaluate
