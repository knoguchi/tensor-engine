#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${CLICKHOUSE:=clickhouse}"
python fetch.py
python labels.py
db=$(mktemp -d)
trap 'rm -rf -- "$db"' EXIT
cat forecast.sql render.sql | "$CLICKHOUSE" local --path "$db" --multiquery >scores.tsv
python check.py
python viewer.py
