#!/usr/bin/env bash
# Overnight runs on user7. ./night/night.sh start [hours] | final [hours] | smoke | status | collect | stop
# user7's disk gets only an AES-256 encrypted bundle and result lines; the key stays here (~/.config/gdn_night.key) and in
# the driver's memory. Jobs unpack into /dev/shm and wipe themselves.
set -euo pipefail
cd "$(dirname "$0")/.."
export SSH_ASKPASS=~/.ssh/projserver-askpass.sh SSH_ASKPASS_REQUIRE=force
KEYF=~/.config/gdn_night.key; R='~/kalpit/gdn_night'
S() { ssh -o ConnectTimeout=20 user7 "$@"; }
start() {
  if S "[ -f $R/pid ] && kill -0 \$(cat $R/pid) 2>/dev/null"; then echo "already running: use status or stop"; exit 1; fi
  mkdir -p ~/.config; (umask 077; openssl rand -hex 32 > $KEYF)
  COPYFILE_DISABLE=1 tar --exclude='__pycache__' --exclude='*.pdf' --exclude='score.json' -czf - -C submission . 2>/dev/null \
    | openssl enc -aes-256-cbc -pbkdf2 -e -pass file:$KEYF \
    | S "umask 077; [ -d $R ] && mv $R $R.old.\$(date +%s); mkdir -p $R/logs && cat > $R/bundle.enc && ls -la $R/bundle.enc"
  { echo "KEY='$(cat $KEYF)'; SMOKE=$1; HOURS=$2; FINAL=${3:-False}"; cat night/driver.py; } | S '~/kalpit/gdn_env/bin/python -'
  sleep 3; S "cat $R/driver.log"
}
case "${1:-status}" in
  start) start False "${2:-8.6}" ;;
  b1) start False "${2:-9}" "'b1'" ;;                    # batch-1 decode experiments
  smoke) start True 0.2 ;;
  final) start False "${2:-14}" True ;;                 # only the final timings, on an idle GPU
  status) S "cat $R/STATUS $R/driver.log; echo; tail -n 40 $R/results.txt 2>/dev/null; echo; echo \"RAM folders: \$(ls -d /dev/shm/.k.* 2>/dev/null | wc -l)\"" ;;
  stop) S "touch $R/STOP; kill \$(cat $R/pid) 2>/dev/null; sleep 3; ls -d /dev/shm/.k.* 2>/dev/null | wc -l" ;;
  collect) O=results/night-$(date +%Y%m%d-%H%M); mkdir -p $O
    S "cd $R && tar -czf - STATUS driver.log results.txt logs \$(ls *.json 2>/dev/null)" | tar -xzf - -C $O
    for f in $O/logs/*.enc; do openssl enc -d -aes-256-cbc -pbkdf2 -pass file:$KEYF -in "$f" -out "${f%.enc}.log" && rm "$f"; done
    echo "$O"; cat $O/STATUS $O/results.txt ;;
esac
