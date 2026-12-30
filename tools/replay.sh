#!/bin/sh
# Runs the identity code over one recording, or over every recording, and prints a report.
#   tools/replay.sh [recordings/<name>]
cd "$(dirname "$0")/.." || exit 1
(cd frontend && npx --yes esbuild ../tools/replay.ts --bundle --platform=node --outfile=../tools/.replay.cjs --log-level=warning) || exit 1
status=0
for dir in ${1:-recordings/*}; do
  [ -f "$dir/people.json" ] || grep -q '"look":' "$dir/log.json" || backend/.venv/bin/python tools/detect_recording.py "$dir" || { status=1; continue; }
  echo "== $dir"
  node tools/.replay.cjs "$dir" || status=1
done
exit $status
