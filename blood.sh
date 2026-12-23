#!/usr/bin/env bash
# Runs `blood` on a copy of this project on the Linux disk, for example: ./blood.sh test
# Blood rejects its package cache on WSL's Windows mounts, which do not keep file permissions.
set -euo pipefail
export PATH="$HOME/.blood/bin:$PATH"

project="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Set BLLAMA_MIRROR to build several checkouts at once.
mirror="${BLLAMA_MIRROR:-$HOME/.cache/bllama-mirror}"
mkdir -p "$mirror"
rsync -a --delete --exclude /.blood --exclude /.git --exclude /models --exclude /.claude "$project/" "$mirror/"
# Models are large and Blood refuses symlinks, so tests read them from the original folder.
export BLLAMA_MODELS="${BLLAMA_MODELS:-$project/models}"
cd "$mirror"
# Unless told what to lint, skip the sources of the packages we depend on.
if [ "$*" = lint ]; then set -- lint src/*.blood tests/*.blood tools/*/*.blood; fi
status=0
blood "$@" || status=$?
# Keep the project's dependency files current after `blood pkg` commands.
cp package.blood package.lock "$project/"
exit "$status"
