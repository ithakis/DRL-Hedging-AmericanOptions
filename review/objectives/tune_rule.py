"""Rule (b) tuned separately on each objective (VaR95, CVaR95, Mean-Std) on the adi_trading VALIDATION paths
(seed 2025, 8,192 paths), same full grid as the VaR-tuned rule (a, b in 0..1 step 0.1, w in W_GRID). No test paths.
Also stores, for each tuned rule, the validation numbers the agents need (VaR95 for the CVaR agent's b,
mean and std of the loss for the Mean-Std agent's M and LAM).

    PYTHONPATH=. python review/objectives/tune_rule.py
Writes review/results/objectives/rule_b_per_objective.json
"""
import itertools
import json
from pathlib import Path

import numpy as np

from review.retrain import analysis as A
from review.retrain.settings import COSTS
from review.objectives.common import MARKET_FLAGS, OBJS, metrics

OUT = Path("review/results/objectives")


def main():
    a = A.block_args("B", MARKET_FLAGS)
    val = A.T.get_market(a, a.val_seed, a.n_val)
    best = {c: {o: None for o in OBJS} for c in COSTS}
    for aa, bb, ww in itertools.product(A.A_GRID, A.A_GRID, A.W_GRID):
        r = A.rollout(val, A.rule_decider("rule", aa, bb, ww), True)
        for c in COSTS:
            p = A.net(r, c)
            m = metrics(p)
            for o in OBJS:
                if best[c][o] is None or m[o] < best[c][o]["val"][o] - 1e-12:
                    L = -p
                    best[c][o] = dict(a=float(aa), b=float(bb), w=float(ww), val=m,
                                      val_mean_loss=float(L.mean()), val_std_loss=float(L.std()))
    OUT.mkdir(parents=True, exist_ok=True)
    out = {str(c): best[c] for c in COSTS}
    (OUT / "rule_b_per_objective.json").write_text(json.dumps(out, indent=1))
    for c in COSTS:
        for o in OBJS:
            b = best[c][o]
            print(f"cost {c:.3f} tuned on {o:8s}: a={b['a']}, b={b['b']}, w={b['w']} | val " +
                  ", ".join(f"{k} {v:.2f}" for k, v in b["val"].items()))


if __name__ == "__main__":
    main()
