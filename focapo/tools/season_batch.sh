#!/bin/bash
# Paper settings (all run_experiment defaults: noise forecaster, seed 42, paper baseline,
# central hourly commitment, tol 1 kW) on one week per season + the June 2025 heatwave.
# Individual, GNE coalition and central planner per week.  Resumable.  Run from focapo/.
cd "$(dirname "$0")/.."
O=results/season_paper; mkdir -p $O
run() {
  s=$1; w=$2; n=${s}_$w
  [ -f $O/$n/financials.csv ] && { echo "skip $n"; return; }
  python run_experiment.py --scenario $s --start-date $w --out $O/$n > $O/$n.log 2>&1 \
    && echo "done $n" || echo "FAIL $n"
}
caffeinate -i -w $$ &          # keep the Mac awake until this script exits
pids=()
for w in 2024-04-15 2024-07-08 2024-10-14 2025-01-13 2025-06-23; do
  ( for s in gne individual central; do run $s $w; done ) & pids+=($!)
done
wait "${pids[@]}"
echo ALL-DONE
