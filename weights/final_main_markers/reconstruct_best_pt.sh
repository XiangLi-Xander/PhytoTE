#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cat best.pt.part-* > best.pt
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c best.pt.sha256
else
  echo "sha256sum not found; skipping checksum verification"
fi
echo "best.pt reconstructed"
