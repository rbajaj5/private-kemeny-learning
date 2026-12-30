#!/bin/sh
# Replay public results without overwriting the checked-in evidence.
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3 -m unittest -v
python3 audit.py > "$work/audit.json"
python3 weak_audit.py > "$work/weak_audit.json"
python3 certificate.py > "$work/certificate.json"
python3 population.py > "$work/population.csv"
python3 benchmark.py "$work"
python3 plot.py "$work"
for file in "$work"/*; do
    cmp "$file" "results/$(basename "$file")"
done
echo "All local results reproduced. See README for the two upstream checks."
