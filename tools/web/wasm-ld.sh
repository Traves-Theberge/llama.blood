#!/bin/sh
# Links with a hard limit of 2 GiB on the memory a page can use.
exec wasm-ld "$@" --max-memory=2147483648
