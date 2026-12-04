#!/usr/bin/env bash
# Fetch a static DIAMOND build (bioconda package) into tools/diamond.
# Used by scripts/find_translation_orthologs.py for reciprocal best hits.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dest="${here}/diamond"
if [[ -x "${dest}" ]]; then
  echo "diamond already present: $(${dest} version | head -1)"
  exit 0
fi
url="https://anaconda.org/bioconda/diamond/2.1.11/download/linux-64/diamond-2.1.11-h5ca1c30_2.tar.bz2"
tmp="$(mktemp -d)"
echo "[download] ${url}"
curl -sL -o "${tmp}/diamond.tar.bz2" "${url}"
tar xjf "${tmp}/diamond.tar.bz2" -C "${tmp}" bin/diamond
mv "${tmp}/bin/diamond" "${dest}"
chmod +x "${dest}"
rm -rf "${tmp}"
echo "installed: $(${dest} version | head -1)"
