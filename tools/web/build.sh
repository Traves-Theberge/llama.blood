#!/usr/bin/env bash
# Builds the browser version into out/web, ready for any static file server:
#   bash tools/web/build.sh && python3 -m http.server 8080 --bind 127.0.0.1 -d out/web
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$here/../.." && pwd)"
out="$project/out/web"
mkdir -p "$out"
BLOOD_WASM_LD="$here/wasm-ld.sh" bash "$project/blood.sh" build llama_blood_web --release \
    --target wasm32-unknown-unknown --emit cdylib -o "$out/llama.blood.wasm"
cp "$here"/{index.html,page.js,worker.js,engine.js} "$out/"
