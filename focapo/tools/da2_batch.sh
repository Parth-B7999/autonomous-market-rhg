#!/bin/bash
# Two-stage stochastic DA (paper rules, --stoch-mode da2) with deterministic RT, tight GNE,
# on the 5 stochastic weeks.  Same flags as the deterministic tight GNE runs (results/gne_tight)
# plus --scenarios 10 --stoch-mode da2.  Resumable.  Run from focapo/.
cd "$(dirname "$0")/.."
O=results/stoch_da2; mkdir -p $O
caffeinate -i bash -c '
for w in 2024-04-15 2024-07-08 2024-10-14 2025-01-13 2025-06-23; do echo $w; done | xargs -P 5 -I{} bash -c "
  [ -f '"$O"'/gne_da2_{}/financials.csv ] || python run_experiment.py --scenario gne --baseline fixed --commit-mode admm --forecaster xgb --tol-rt 1e-3 --tol-da 1e-3 --scenarios 10 --stoch-mode da2 --start-date {} --out '"$O"'/gne_da2_{} > '"$O"'/gne_da2_{}.log 2>&1; echo done {}"
echo ALL-DONE'
