"""Per-objective table on the test set (seed 4242, 8,192 paths, adi_trading market).

For each reported objective (VaR95, CVaR95, Mean-Std) there is a rule (b) tuned on that objective and a DRL agent
trained and selected on that objective, all on validation (seed 2025) only. Test paths are used here once for the new
agents; nothing below feeds back into any choice.
  VaR agents   : logs_torch/final/HestonP_var_spread<c>_seed<s>_FINAL       (frozen final agent, PR #8)
  CVaR agents  : logs_torch/objectives/HestonP_cvar_spread<c>_seed<s>_OBJ
  Mean-Std     : logs_torch/objectives/HestonP_meanstd_spread<c>_seed<s>_OBJ
selected = best validation score on its own objective over the 10 seeds; median = lower median of that score.
SEs: bootstrap over test paths (1,000 resamples); gains are paired (same resamples). Positive gain = DRL better.

    PYTHONPATH=. python review/objectives/table.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from review.retrain import analysis as A
from review.retrain.settings import COSTS
from review.objectives.common import LABEL, MARKET_FLAGS, OBJS, metrics

OUT = Path("review/results/objectives")
DIRS = dict(var=("logs_torch/final", "FINAL"), cvar=("logs_torch/objectives", "OBJ"),
            meanstd=("logs_torch/objectives", "OBJ"))
N_BOOT = 1000


def load_runs(obj, c):
    d0, tag = DIRS[obj]
    runs = []
    for d in sorted(Path(d0).glob(f"HestonP_{obj}_spread{c}_seed*_{tag}")):
        if (d / "results.json").exists():
            r = json.load(open(d / "results.json"))
            tp = np.load(d / "test_pnl.npy")
            runs.append(dict(seed=int(json.load(open(d / "config.json"))["seed"]), val=r["val_score"],
                             pnl=tp[:, 0], cost=tp[:, 1]))
    runs.sort(key=lambda x: x["val"])
    return runs


def main():
    a = A.block_args("B", MARKET_FLAGS)
    test = A.T.get_market(a, 4242, 8192)
    P = test["S"].shape[0]
    idx = np.random.default_rng(7).integers(0, P, (N_BOOT, P))
    rules = json.load(open(OUT / "rule_b_per_objective.json"))
    rows, diag, seeds = [], [], []
    for c in COSTS:
        pol = {}
        for k in ["delta", "DG", "DV"]:
            r = A.rollout(test, A.rule_decider(k), True)
            pol[{"delta": "Delta"}.get(k, k)] = (A.net(r, c), c * r["ob"])
        for o in OBJS:
            rb = rules[str(c)][o]
            r = A.rollout(test, A.rule_decider("rule", rb["a"], rb["b"], rb["w"]), True)
            pol[f"Rule (b) tuned on {LABEL[o]} (a={rb['a']}, b={rb['b']}, w={rb['w']})"] = (A.net(r, c), c * r["ob"])
        runs = {o: load_runs(o, c) for o in OBJS}
        for o in OBJS:
            if runs[o]:
                sel, med = runs[o][0], runs[o][(len(runs[o]) - 1) // 2]
                pol[f"DRL trained on {LABEL[o]}, selected (seed {sel['seed']})"] = (sel["pnl"], sel["cost"])
                pol[f"DRL trained on {LABEL[o]}, median (seed {med['seed']})"] = (med["pnl"], med["cost"])
        boot = {k: metrics(p[idx]) for k, (p, _) in pol.items()}
        for k, (p, cs) in pol.items():
            m = metrics(p)
            rows.append(dict(cost=c, policy=k, **{o: m[o] for o in OBJS},
                             **{f"{o}_se": float(boot[k][o].std(ddof=1)) for o in OBJS}, mean_cost=float(cs.mean())))
        for o in OBJS:
            k_rule = [k for k in pol if k.startswith(f"Rule (b) tuned on {LABEL[o]} ")][0]
            rule_val = metrics(pol[k_rule][0])[o]
            for rr in runs[o]:
                seeds.append(dict(cost=c, objective=o, seed=rr["seed"], val=rr["val"], test=metrics(rr["pnl"])[o],
                                  gain_vs_rule=rule_val - metrics(rr["pnl"])[o]))
            for kind in ["selected", "median"]:
                ks = [k for k in pol if k.startswith(f"DRL trained on {LABEL[o]}, {kind}")]
                if not ks:
                    continue
                g = rule_val - metrics(pol[ks[0]][0])[o]
                gb = boot[k_rule][o] - boot[ks[0]][o]
                diag.append(dict(cost=c, objective=LABEL[o], agent=ks[0], rule=k_rule, rule_value=rule_val,
                                 drl_value=rule_val - g, gain=g, gain_se=float(gb.std(ddof=1)),
                                 gain_pct=100 * g / rule_val,
                                 seeds_beating_rule=int(sum(s["gain_vs_rule"] > 0 for s in seeds
                                                            if s["cost"] == c and s["objective"] == o)),
                                 n_seeds=len(runs[o])))
    OUT.mkdir(parents=True, exist_ok=True)
    df, dg, ds = pd.DataFrame(rows), pd.DataFrame(diag), pd.DataFrame(seeds)
    df.to_csv(OUT / "table_full.csv", index=False)
    dg.to_csv(OUT / "table_own_objective.csv", index=False)
    ds.to_csv(OUT / "seeds.csv", index=False)
    md = ["# Each method on each objective: test seed 4242 (8,192 paths), adi_trading market", "",
          "All tuning and selection on validation (seed 2025). Lower is better. Bootstrap SE in brackets.", "",
          "## DRL vs the rule tuned on the same objective", "",
          "| Cost | Objective | Rule (b) tuned on it | DRL trained on it | Gain (SE) | Gain % | Seeds beating rule |",
          "|---|---|---|---|---|---|---|"]
    for _, r in dg.iterrows():
        md.append(f"| {r.cost:.1%} | {r.objective} | {r.rule_value:.2f} | {r.drl_value:.2f} ({r.agent.split(', ')[1]}) | "
                  f"{r.gain:+.2f} ({r.gain_se:.2f}) | {r.gain_pct:+.1f}% | {r.seeds_beating_rule}/{r.n_seeds} |")
    md += ["", "## Full table", "", "| Cost | Policy | VaR95 | CVaR95 | Mean-Std | E[cost] |", "|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        md.append(f"| {r.cost:.1%} | {r.policy} | {r['var']:.2f} ({r.var_se:.2f}) | {r.cvar:.2f} ({r.cvar_se:.2f}) | "
                  f"{r.meanstd:.2f} ({r.meanstd_se:.2f}) | {r.mean_cost:.2f} |")
    (OUT / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
