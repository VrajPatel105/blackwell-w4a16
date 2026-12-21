#!/usr/bin/env bash
# Sweep K_TILE of kernel 01 (COARSEN follows from it) and print % of ceiling per shape.
#
#   scripts/sweep_tiles.sh                      K_TILE 128 256 512, 3 runs each, ceiling 765
#   KTILES="128 256" RUNS=5 scripts/sweep_tiles.sh
#
# Builds into build_sweep/ so build/ is untouched. A K_TILE the kernel gets wrong shows FAIL.
set -euo pipefail
cd "$(dirname "$0")/.."

KTILES=${KTILES:-"128 256 512"}
RUNS=${RUNS:-3}
CEILING=${CEILING:-765}
CASES="4096x4096_1 4096x1024_1 4096x14336_1 14336x4096_1"
RAW=$(mktemp)
trap 'rm -f "$RAW"' EXIT

for KT in $KTILES; do
    echo "K_TILE=$KT: building" >&2
    cmake -S . -B build_sweep -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_FLAGS="-DW4A16_K_TILE=$KT" >/dev/null
    cmake --build build_sweep -j >/dev/null
    for c in $CASES; do
        for r in $(seq "$RUNS"); do
            ./build_sweep/w4a16 --bench --case "$c" --ceiling "$CEILING" 2>/dev/null \
              | awk -v kt="$KT" -v c="$c" '$1==c && $2 ~ /^01_/ { if ($3=="PASS") print kt, c, $5, $7; else print kt, c, "FAIL", "FAIL" }' >> "$RAW" || true
        done
    done
done

mkdir -p results
python3 -I - "$RAW" "$CEILING" <<'PY' | tee results/sweep_tiles.txt
import sys, statistics as st
raw, ceiling = sys.argv[1], sys.argv[2]
rows = {}
for line in open(raw):
    kt, case, ms, pct = line.split()
    rows.setdefault((int(kt), case), []).append((ms, pct))
cases = ["4096x4096_1", "4096x1024_1", "4096x14336_1", "14336x4096_1"]
print(f"\nmedian % of {ceiling} GB/s (ms in brackets), flushed bench\n")
print(f"{'K_TILE':>7}  " + "  ".join(f"{c:>20}" for c in cases))
for kt in sorted({k for k, _ in rows}):
    cells = []
    for c in cases:
        v = rows.get((kt, c), [])
        if not v or any(m == "FAIL" for m, _ in v):
            cells.append(f"{'FAIL':>20}")
        else:
            ms  = st.median(float(m) for m, _ in v)
            pct = st.median(float(p) for _, p in v)
            cells.append(f"{pct:6.2f}% [{ms*1000:6.2f} us]".rjust(20))
    print(f"{kt:>7}  " + "  ".join(cells))
PY
