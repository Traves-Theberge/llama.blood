#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

# On Windows `python3` may be a Microsoft Store stub, so check that the interpreter really runs.
PYTHON=""
for candidate in python3 python; do
  if "${candidate}" -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; then
    PYTHON="${candidate}"
    break
  fi
done
if [[ -z "${PYTHON}" ]]; then
  echo "ERROR: Python 3.10+ not found (tried python3, python)." >&2
  exit 1
fi

echo "==> [1/3] Running llama_blood_parity.py self-test (7 suites)..."
"${PYTHON}" parity/llama_blood_parity.py self-test

echo "==> [2/3] Inspecting synthetic GGUF v3 fixture..."
"${PYTHON}" parity/llama_blood_parity.py inspect-gguf parity/fixtures/synthetic_valid.gguf >/dev/null
echo "    OK: synthetic_valid.gguf passed header, alignment, and bounds checks."

echo "==> [3/3] Checking fixtures against freshly generated data..."
"${PYTHON}" parity/llama_blood_parity.py check-fixtures

echo "Baseline parity checks PASSED."
