#!/usr/bin/env bash
# Copies the Kaggle username from project.env into kaggle/kernel-metadata.json.
set -euo pipefail
cd "$(dirname "$0")/.."
source ./project.env
[[ "$KAGGLE_USER" != YOUR_* ]] || { echo "Set KAGGLE_USER in project.env first"; exit 1; }
sed -i "s/YOUR_KAGGLE_USERNAME/$KAGGLE_USER/g" kaggle/kernel-metadata.json
grep -n "$KAGGLE_USER" kaggle/kernel-metadata.json
echo "kernel-metadata.json updated"
