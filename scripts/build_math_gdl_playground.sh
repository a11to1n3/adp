#!/usr/bin/env bash
# Export a Math for GDL marimo playground to a static page that runs in the browser (Pyodide).
# Usage, from the repo root:  scripts/build_math_gdl_playground.sh 02-groups
# Reads blog/math-gdl-<part>-playground.py and writes blog/math-gdl-<part>-playground/.
# The page must be served over HTTP; opening index.html from disk does not work.
set -euo pipefail

part="${1:?usage: $0 <part>, e.g. 02-groups}"
src="blog/math-gdl-${part}-playground.py"
out="blog/math-gdl-${part}-playground"

python3 "$src"                       # runs every cell; any failing assert stops the build
# Export into a fresh folder and swap it in: re-exporting over an existing folder can hang.
tmp="${out}.building"
rm -rf "$tmp"
marimo export html-wasm "$src" -o "$tmp" --mode run --show-code -f < /dev/null
rm -f "$tmp/CLAUDE.md"               # marimo's editor prompt; not for the public site
rm -rf "$out"
mv "$tmp" "$out"
echo "built $out ($(du -sh "$out" | cut -f1))"
