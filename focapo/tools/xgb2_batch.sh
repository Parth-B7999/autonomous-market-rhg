#!/bin/bash
# Laptop batch with the combined forecaster (--forecaster xgb2): central benchmark and
# tight-tolerance GNE for every week.  Resumable: weeks with a financials.csv are skipped.
# caffeinate keeps the Mac from idle-sleeping while it runs (a closed lid still sleeps).
#   bash tools/xgb2_batch.sh            # from focapo/;  P=<parallel GNE runs> (default 5)
cd "$(dirname "$0")/.."
O=results/xgb2; mkdir -p $O
P=${P:-5}
run() {  # name, args...
  n=$1; shift
  [ -f $O/$n/financials.csv ] && { echo "skip $n"; return; }
  python run_experiment.py "$@" --out $O/$n > $O/$n.log 2>&1 && echo "done $n" || echo "FAIL $n"
}
export -f run; export O
caffeinate -i bash -c '
  cat chtc/params/weeks_ok.txt | xargs -P 2 -I{} bash -c "run central_{} --scenario central --baseline fixed --forecaster xgb2 --start-date {}"
  cat chtc/params/weeks_ok.txt | xargs -P '"$P"' -I{} bash -c "run gne_tight_{} --scenario gne --baseline fixed --commit-mode admm --forecaster xgb2 --tol-rt 1e-3 --tol-da 1e-3 --start-date {}"
  echo ALL-DONE
'
