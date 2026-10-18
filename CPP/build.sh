#!/bin/bash
# Compile Hawkes simulation (C++) to WebAssembly
set -e

EMCC=/usr/lib/emscripten/em++
OUT=web

mkdir -p "$OUT"

$EMCC "Ogarta thinning.cpp" bindings.cpp \
  -o "$OUT/hawkes.js" \
  -O2 \
  -s EXPORTED_FUNCTIONS='["_hawkes_simulate","_hawkes_get_events","_hawkes_simulate_full","_hawkes_get_bound","_hawkes_get_bound_len"]' \
  -s EXPORTED_RUNTIME_METHODS='["HEAPF64"]' \
  -s ALLOW_MEMORY_GROWTH=1 \
  -s MODULARIZE=1 \
  -s EXPORT_NAME="createHawkesModule" \
  --no-entry

echo "Built → $OUT/hawkes.js + $OUT/hawkes.wasm"
