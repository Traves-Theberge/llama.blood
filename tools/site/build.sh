#!/usr/bin/env bash
# Builds the website into out/site, ready for GitHub Pages or any static file server:
#   bash tools/site/build.sh && python3 -m http.server 8080 --bind 127.0.0.1 -d out/site
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$here/../.." && pwd)"
out="$project/out/site"
mkdir -p "$out/run"
bash "$project/tools/web/build.sh"
cp "$project"/out/web/{index.html,page.js,worker.js,engine.js,llama.blood.wasm} "$out/run/"
BLOOD_WASM_LD="$project/tools/web/wasm-ld.sh" bash "$project/blood.sh" build llama_blood_drip --release \
    --target wasm32-unknown-unknown --emit cdylib -o "$out/drip.wasm"
bash "$project/blood.sh" build llama_blood_site.main -o "$HOME/.cache/llama-blood-site"
"$HOME/.cache/llama-blood-site" "$project" "$out"
cp "$here"/assets/* "$out/"
# The demo's rigged file: its sizes multiply to more than 64 bits can hold.
cp "$project/parity/fixtures/malformed/tensor_size_wrap.gguf" "$out/rigged.gguf"
# GitHub Pages would otherwise run Jekyll.
touch "$out/.nojekyll"
