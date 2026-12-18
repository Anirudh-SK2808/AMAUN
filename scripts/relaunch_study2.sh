#!/usr/bin/env bash
# Study 2: start or resume the full registered queue on both GPUs (the run host's restart hook,
# /root/early_stop/auto_recover.sh, runs it after every container restart: odd dates, ~06:20 IST;
# deployed as <deploy>/relaunch.sh -> scripts/relaunch_study2.sh). One launcher over both GPUs,
# longest first; each job's vLLM server holds VLLM_SHARE of its card (default 0.40); a server that
# cannot start is retried every 5 min for 2 h. The launcher resumes every unfinished run from its
# checkpoint and skips finished ones. Does nothing while a Study 2 launcher is alive.
# When nothing of Study 2 is alive (after a restart, always), its run locks are stale -- their PIDs
# belong to a previous boot -- and its vLLM clients' export folders orphaned: both are cleared first.
# DRY_RUN=1: print the plan (launcher --dry-run), change nothing.
set -u
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root
export OMP_NUM_THREADS=12 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
cd "$ROOT" || exit 1
mkdir -p results/actual
LOG=results/actual/relaunch.log
DRY=${DRY_RUN:-0}
# 0.40 (owner, 2026-12-18): 31.9 GiB, about 14 GiB clear of Gemma 4's measured 33.9 GiB peak on an
# 80 GB card; 0.5 left 4-5 GiB, untested by Phase 0 (which ran at 0.36).
SHARE=${VLLM_SHARE:-0.40}
say() { echo "$(date -Is) $*" | tee -a "$LOG"; }
exec 8>results/actual/relaunch.lock; flock -n 8 || { say "another relaunch is running -- nothing to do"; exit 0; }
CMD=(.venv/bin/python scripts/launch_study2.py --gpus 0 1 --vllm-share "$SHARE"
     --vllm-retry-minutes 120 --vllm-retry-every 300)
if pgrep -f "[s]cripts/launch_study2.py --gpus" >/dev/null; then
  say "a Study 2 launcher is alive -- nothing to do"; exit 0
fi
if ! pgrep -f "[r]un_study2.py|[r]un_federated_study2.py" >/dev/null && ! pgrep -f "[v]llm serve $ROOT" >/dev/null; then
  locks=$(ls results/actual/launcher/*.lock 2>/dev/null | wc -l)
  exports=$(ls -d results/vllm_adapters/client-* 2>/dev/null | wc -l)
  if [ "$DRY" = 0 ]; then
    if [ "$locks" -gt 0 ]; then
      mkdir -p results/actual/launcher/stale-locks
      mv results/actual/launcher/*.lock results/actual/launcher/stale-locks/
    fi
    rm -rf results/vllm_adapters/client-*
  fi
  say "nothing of Study 2 alive: cleared $locks stale lock(s) and $exports orphaned vLLM export folder(s)"
fi
COMMIT=$(cat COMMIT 2>/dev/null || echo unknown)
if [ "$DRY" != 0 ]; then
  say "dry run: would start (commit $COMMIT): ${CMD[*]}"
  "${CMD[@]}" --dry-run 2>&1 | tee -a "$LOG"
  exit 0
fi
# Provenance (the host has no git): every session's commit, in this log and in each run's folder.
say "starting the full queue (commit $COMMIT): ${CMD[*]}"
for run in results/actual/study2-*; do
  [ -d "$run" ] && echo "$(date -Is) session starts on commit $COMMIT" >> "$run/COMMITS.log"
done
setsid nohup "${CMD[@]}" >> results/actual/launcher-full.log 2>&1 < /dev/null 8>&- &
say "launcher pid $!"
