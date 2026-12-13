#!/bin/bash
# Two-stage stochastic DA (paper rules, --stoch-mode da2) with deterministic RT, tight GNE,
# on the 5 stochastic weeks.  Same flags as the deterministic tight GNE runs (results/gne_tight)
# plus --scenarios 10 --stoch-mode da2.  Resumable.  Run from focapo/.
# Optional arg: H2 floor rule, each (default) or expected -> results/stoch_da2_h2exp.
cd "$(dirname "$0")/.."
H2=${1:-each}
O=results/stoch_da2; [ "$H2" = expected ] && O=results/stoch_da2_h2exp
mkdir -p $O
run() {
  n=gne_da2_$1
  [ -f $O/$n/financials.csv ] && { echo "skip $n"; return; }
  python run_experiment.py --scenario gne --baseline fixed --commit-mode admm --forecaster xgb \
    --tol-rt 1e-3 --tol-da 1e-3 --scenarios 10 --stoch-mode da2 --stoch-h2 $H2 --start-date $1 \
    --out $O/$n > $O/$n.log 2>&1 && echo "done $n" || echo "FAIL $n"
}
caffeinate -i -w $$ &          # keep the Mac awake until this script exits
pids=()
for w in 2024-04-15 2024-07-08 2024-10-14 2025-01-13 2025-06-23; do run $w & pids+=($!); done
wait "${pids[@]}"
echo ALL-DONE
