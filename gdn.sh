#!/usr/bin/env bash
# Run the submission on user7 without leaving the code there.
#   ./gdn.sh eval [evaluate.py flags]     e.g. ./gdn.sh eval --slots gated_rmsnorm --kernels-only --quick
#   ./gdn.sh baseline [flags]             the organizers' baseline vs itself
#   ./gdn.sh py script.py [args]          run a script that sits in submission/
# Results: results/<time>-<mode>.json (score) and .log (full output).
set -uo pipefail
cd "$(dirname "$0")"
export SSH_ASKPASS=~/.ssh/projserver-askpass.sh SSH_ASKPASS_REQUIRE=force
MODE=${1:-eval}; shift || true
TS=$(date +%Y%m%d-%H%M%S)
mkdir -p results
OUT=results/$TS-$MODE
B64=$(base64 < remote_run.sh | tr -d '\n')
ARGS=$(printf '%q ' "$MODE" "$@")
ENVS=$(env | grep '^GDNK_[A-Z0-9_]*=[A-Za-z0-9_.]*$' | tr '\n' ' ' || true)   # experiment switches
# The script travels as an argument and the code as a tar on stdin, both inside the encrypted SSH channel.
COPYFILE_DISABLE=1 tar --exclude='.build' --exclude='__pycache__' --exclude='score.json' -czf - -C "${GDN_SUB:-submission}" . \
  | ssh -o ServerAliveInterval=30 user7 "$ENVS bash -c \"\$(echo $B64 | base64 -d)\" remote_run $ARGS" \
    > "$OUT.stdout" 2> "$OUT.log"
RC=$?
tail -n 60 "$OUT.log"
if grep -q '===SCORE_JSON===' "$OUT.stdout"; then
  sed -n '/===SCORE_JSON===/,$p' "$OUT.stdout" | tail -n +2 > "$OUT.json"
  echo "score -> $OUT.json"
fi
rm -f "$OUT.stdout"
exit $RC
