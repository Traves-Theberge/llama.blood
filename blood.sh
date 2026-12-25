#!/usr/bin/env bash
# Runs `blood` on a copy of this project on the Linux disk, for example: ./blood.sh test
# Blood rejects its package cache on WSL's Windows mounts, which do not keep file permissions.
set -euo pipefail
export PATH="$HOME/.blood/bin:$PATH"

project="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Set LLAMA_BLOOD_MIRROR to build several checkouts at once.
mirror="${LLAMA_BLOOD_MIRROR:-$HOME/.cache/llama-blood-mirror}"
mkdir -p "$mirror"
rsync -a --delete --exclude /.blood --exclude /.git --exclude /models --exclude /.claude "$project/" "$mirror/"
# Models are large and Blood refuses symlinks, so tests read them from the original folder.
export LLAMA_BLOOD_MODELS="${LLAMA_BLOOD_MODELS:-$project/models}"
cd "$mirror"
# Unless told what to lint, skip the sources of the packages we depend on.
if [ "$*" = lint ]; then set -- lint src/*.blood tests/*.blood tools/*/*.blood; fi
# The longest tests take most of the usual 30 seconds, and more when the computer is busy.
export BLOOD_TEST_TIMEOUT_MS="${BLOOD_TEST_TIMEOUT_MS:-90000}"
status=0
blood "$@" || status=$?
# Keep the project's dependency files current after `blood pkg` commands.
cp package.blood package.lock "$project/"
exit "$status"
