#!/bin/bash
# One HTCondor job = one simulation.  Usage: run_job.sh <name> <week> <run_experiment args...>
set -e
NAME=$1; WEEK=$2; shift 2
tar -xzf bundle.tar.gz
[ -f "$WEEK.tar.gz" ] && tar -xzf "$WEEK.tar.gz"
[ -f "${WEEK}_v2.tar.gz" ] && tar -xzf "${WEEK}_v2.tar.gz"   # forecaster v2 models (job_xgb2.sub)
export FOCAPO_DATA_DIR=$PWD/data/raw
export MPLBACKEND=Agg
# Full CHTC Gurobi license: only for jobs from job_gurobi.sub (they reserve a GUROBI
# concurrency token).  Plain job.sub jobs keep the size-limited pip license.
if [ "${FOCAPO_GUROBI_LIC:-0}" = 1 ]; then
  LIC=/software/groups/gurobi_opt/gurobi.lic
  [ -r "$LIC" ] || { echo "ERROR: $LIC not visible in the job" >&2; exit 3; }
  export GRB_LICENSE_FILE=$LIC
  echo "license file keys: $(grep -oE '^[A-Z_]+' $LIC | sort -u | tr '\n' ' ')"
  python -c "import gurobipy as gp; e=gp.Env(); print('gurobi', gp.gurobi.version(), 'license OK'); e.dispose()"
fi
python focapo/run_experiment.py --start-date "$WEEK" "$@" --out out/$NAME
tar -czf $NAME.tar.gz -C out $NAME
rm -rf focapo data out bundle.tar.gz "$WEEK.tar.gz" "${WEEK}_v2.tar.gz"
