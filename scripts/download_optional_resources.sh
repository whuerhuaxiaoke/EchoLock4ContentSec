#!/usr/bin/env bash
set -euo pipefail

if [[ "${ECHOLOCK_ALLOW_BIG_DOWNLOAD:-0}" != "1" ]]; then
  echo "Large downloads are disabled. Set ECHOLOCK_ALLOW_BIG_DOWNLOAD=1 after license and storage review." >&2
  exit 1
fi

echo "This script is a placeholder for user-approved resource acquisition."
echo "Review docs/resource_audit.md before downloading datasets or model weights."
