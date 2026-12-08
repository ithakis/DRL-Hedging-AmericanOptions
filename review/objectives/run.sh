#!/bin/bash
# Per-objective agents: same FINAL pipeline as review/warmstart/run_final.sh (adi_trading market, kernel target,
# warm start, 20k episodes, seeds 1-10, test seed 4242), but trained AND selected on another objective:
#   OBJ=cvar    : pre-commitment RU objective -(L - b)^+ with b = VaR95 of the CVaR-tuned rule (b) on validation
#                 (Rockafellar-Uryasev: the CVaR minimiser has b = VaR95); selection on validation CVaR95.
#   OBJ=meanstd : pre-commitment variance embedding -(L + LAM (L - M)^2), M = mean loss and
#                 LAM = 1.645 / (2 std loss) of the Mean-Std-tuned rule (b) on validation; selection on validation Mean-Std.
# Warm start and band = the rule (b) tuned on the same objective (review/results/objectives/rule_b_per_objective.json).
#   PYTHONPATH=. OBJ=cvar bash review/objectives/run.sh [SEEDS] [P]
set -u
SEEDS=${1:-"1 2 3 4 5 6 7 8 9 10"}; P=${2:-6}
export OBJ=${OBJ:?set OBJ=cvar or OBJ=meanstd} EPISODES=${EPISODES:-20000} OUT=${OUT:-logs_torch/objectives}
mkdir -p $OUT/_stdout
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python - "$SEEDS" <<'PY' | xargs -P "$P" -L 1 bash -c 'echo "$(date +%H:%M) start $0"; python train_d4pg.py "$@" > "$OUT/_stdout/$0.log" 2>&1; echo "$(date +%H:%M) end $0 (exit $?)"'
import json, os, sys
from pathlib import Path
from review.retrain.settings import COSTS, train_args, run_name
seeds = [int(s) for s in sys.argv[1].split()]
OBJ, OUT, EP = os.environ["OBJ"], os.environ["OUT"], os.environ["EPISODES"]
rules = json.load(open("review/results/objectives/rule_b_per_objective.json"))
for s in seeds:
    for c in COSTS:
        rb = rules[str(c)][OBJ]
        name = run_name("B", c, s).replace("_var_", f"_{OBJ}_") + "_OBJ"
        if Path(f"{OUT}/{name}/results.json").exists():
            continue
        args = train_args("B", c, s, out=OUT)
        args[args.index("--run_name") + 1] = name
        args[args.index("--obj_func") + 1] = OBJ  # validation selection on this objective
        if OBJ == "cvar":
            pre = ["--precommit_b", f"{round(rb['val']['var'], 2)}"]
        else:
            pre = ["--precommit_meanvar", f"{rb['val_mean_loss']:.4f},{1.645 / (2 * rb['val_std_loss']):.6f}"]
        args += ["--market_dir", "../DRL-Hedging-retrain/markets", "--n_train_paths", "40000",
                 "--pricing_backend", "adi_trading", "--table_dir", "../DRL-Hedging-retrain/pricing_tables",
                 "--extra_obs", "--kernel_mx", "3", "--kernel_atm_fix", "--n_envs", "16",
                 "--train_episodes", EP, "--val_every", "500", "--test_seed", "4242",
                 "--warm_rule", f"{rb['a']},{rb['b']},{rb['w']}", "--residual_scale", "0.5",
                 "--actor_freeze_episodes", "1000", "--band", str(rb["w"]),
                 "--actor_sizes", "64,64,64", "--critic_sizes", "64,64,64", "--activation", "swish3",
                 "--lr", "6e-4", "--actor_lr", "3e-4", "--ema_decay", "0.999", "--tau", "0.003",
                 "--noise_mode", "pre", "--sigma", "1.0", "--sigma_floor", "0.2",
                 "--train_obj", "mean"] + pre
        print(name + " " + " ".join(args))
PY
echo "objective $OBJ finished $(date)"
