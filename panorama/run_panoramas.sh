#!/bin/bash
# Generate the 14 panoramas of prompts.json for a list of seeds with one method.
# Usage: METHOD=maxcd|gsc SEEDS="$SEED ..." W=4608 bash run_panoramas.sh
# Outputs: results/${METHOD}/${prompt_key}_s${seed}/0.png (+ meta.json)
set -e
cd "$(dirname "$0")"
METHOD=${METHOD:-maxcd}; SEEDS=${SEEDS:?set SEEDS to one or more integer seeds}; W=${W:-4608}; EXTRA=${EXTRA:-}
for SEED in $SEEDS; do
  python -c "
import json
for k, v in json.load(open('prompts.json')).items():
    print(f'{k}\t{v}')
" | while IFS=$'\t' read -r key prompt; do
    out="results/${METHOD}/${key}_s${SEED}"
    if [ -f "$out/0.png" ]; then echo "skip $out"; continue; fi
    python ${METHOD}_imagegen.py --prompt "$prompt" --W "$W" --seed "$SEED" $EXTRA --outdir "$out"
  done
done
