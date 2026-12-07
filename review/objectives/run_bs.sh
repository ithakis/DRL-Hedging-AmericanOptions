#!/bin/bash
# Black-Scholes (block A) agents per objective: EXACTLY the PR #3 block-A pipeline (step-wise distributional
# objective as in Cao et al., 40k episodes, seeds 1-5, val seed 2025, test seed 654), with --obj_func set to the
# objective (training AND validation selection). The VaR95 agents are the existing PR #3 runs BS_var_*.
#   PYTHONPATH=. OBJ=cvar bash review/objectives/run_bs.sh [SEEDS] [P]
set -u
SEEDS=${1:-"1 2 3 4 5"}; P=${2:-6}
export OBJ=${OBJ:?set OBJ=cvar or OBJ=meanstd} OUT=${OUT:-logs_torch/objectives_bs} MARKETS=${MARKETS:-../DRL-Hedging-retrain/markets}
mkdir -p $OUT/_stdout
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python - "$SEEDS" <<'PY' | xargs -P "$P" -L 1 bash -c 'echo "$(date +%H:%M) start $0"; python train_d4pg.py "$@" > "$OUT/_stdout/$0.log" 2>&1; echo "$(date +%H:%M) end $0 (exit $?)"'
import os, sys
from pathlib import Path
from review.retrain.settings import COSTS, train_args, run_name
OBJ, OUT = os.environ["OBJ"], os.environ["OUT"]
for s in [int(x) for x in sys.argv[1].split()]:
    for c in COSTS:
        name = run_name("A", c, s).replace("_var_", f"_{OBJ}_")
        if Path(f"{OUT}/{name}/results.json").exists():
            continue
        args = train_args("A", c, s, out=OUT)
        args[args.index("--run_name") + 1] = name
        args[args.index("--obj_func") + 1] = OBJ
        args += ["--market_dir", os.environ["MARKETS"]]
        print(name + " " + " ".join(args))
PY
echo "BS objective $OBJ finished $(date)"
