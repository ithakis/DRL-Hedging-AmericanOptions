"""Black-Scholes (block A) per-objective table on the PR #3 test set (seed 654, 8,192 paths).

Rule (b) for BS = gamma-fraction rule with no-trade band (a in 0..1, w in W_GRID; no vega), tuned on VALIDATION
(seed 2025) separately for VaR95, CVaR95 and Mean-Std. DRL agents: step-wise objective (PR #3 pipeline), 5 seeds,
selected = best validation score on its own objective, median = lower median.
  VaR95    : logs_torch/retrain/BS_var_spread<c>_seed<s>          (existing PR #3 agents)
  CVaR95   : logs_torch/objectives_bs/BS_cvar_spread<c>_seed<s>
  Mean-Std : logs_torch/objectives_bs/BS_meanstd_spread<c>_seed<s>
Every policy is rolled out here on the same test paths (agents via policy_best.npz; checked against test_pnl.npy).
SEs: bootstrap over test paths (1,000 resamples), paired for gains.  Gamma ratio as review/retrain/analysis.py.

    PYTHONPATH=. python review/objectives/table_bs.py [--markets ../DRL-Hedging-retrain/markets]
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from review.retrain import analysis as A
from review.retrain.settings import COSTS
from review.objectives.common import LABEL, OBJS, metrics

OUT = Path("review/results/objectives_bs")
DIRS = dict(var=("logs_torch/retrain", "BS_var"), cvar=("logs_torch/objectives_bs", "BS_cvar"),
            meanstd=("logs_torch/objectives_bs", "BS_meanstd"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", default="../DRL-Hedging-retrain/markets")
    args = ap.parse_args()
    a = A.block_args("A", ["--market_dir", args.markets])
    val, test = A.T.get_market(a, a.val_seed, a.n_val), A.T.get_market(a, a.test_seed, a.n_test)
    P = test["S"].shape[0]
    idx = np.random.default_rng(7).integers(0, P, (A.N_BOOT, P))

    # rule tuning on validation, per cost and objective (b = 0: gamma-fraction rule + band)
    rules = {c: {} for c in COSTS}
    for aa, ww in itertools.product(A.A_GRID, A.W_GRID):
        r = A.rollout(val, A.rule_decider("rule", aa, 0.0, ww), False)
        for c in COSTS:
            m = metrics(A.net(r, c))
            for o in OBJS:
                if o not in rules[c] or m[o] < rules[c][o]["val"][o] - 1e-12:
                    rules[c][o] = dict(a=float(aa), w=float(ww), val=m)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rule_per_objective.json").write_text(json.dumps({str(c): v for c, v in rules.items()}, indent=1))

    rows, diag, seeds = [], [], []
    for c in COSTS:
        pol = {}
        for k, lab in [("delta", "Delta"), ("DG", "DG")]:
            r = A.rollout(test, A.rule_decider(k), False)
            pol[lab] = (A.net(r, c), c * r["ob"], r["gamma_ratio"])
        for o in OBJS:
            rb = rules[c][o]
            r = A.rollout(test, A.rule_decider("rule", rb["a"], 0.0, rb["w"]), False)
            pol[f"Rule tuned on {LABEL[o]} (a={rb['a']}, w={rb['w']})"] = (A.net(r, c), c * r["ob"], r["gamma_ratio"])
        runs = {}
        for o in OBJS:
            d0, pre = DIRS[o]
            rr = []
            for d in sorted(Path(d0).glob(f"{pre}_spread{c}_seed*")):
                if not (d / "results.json").exists():
                    continue
                res = A.rollout(test, A.policy_decider(d / "policy_best.npz")[0], False)
                p = A.net(res, c)
                tp = np.load(d / "test_pnl.npy")[:, 0] if (d / "test_pnl.npy").exists() else None
                chk = float(np.abs(p - tp).max()) if tp is not None else np.nan
                rr.append(dict(seed=int(d.name.split("seed")[-1]), val=json.load(open(d / "results.json"))["val_score"],
                               pnl=p, cost=c * res["ob"], gr=res["gamma_ratio"], check=chk))
            rr.sort(key=lambda x: x["val"])
            runs[o] = rr
            if rr:
                for kind, x in (("selected", rr[0]), ("median", rr[(len(rr) - 1) // 2])):
                    pol[f"DRL trained on {LABEL[o]}, {kind} (seed {x['seed']}, of {len(rr)})"] = (x["pnl"], x["cost"], x["gr"])
        boot = {k: metrics(v[0][idx]) for k, v in pol.items()}
        for k, (p, cs, gr) in pol.items():
            m = metrics(p)
            rows.append(dict(cost=c, policy=k, **{o: m[o] for o in OBJS},
                             **{f"{o}_se": float(boot[k][o].std(ddof=1)) for o in OBJS},
                             mean_cost=float(cs.mean()), gamma_ratio=gr))
        for o in OBJS:
            k_rule = [k for k in pol if k.startswith(f"Rule tuned on {LABEL[o]} ")][0]
            rv = metrics(pol[k_rule][0])[o]
            for x in runs[o]:
                seeds.append(dict(cost=c, objective=o, seed=x["seed"], val=x["val"], test=metrics(x["pnl"])[o],
                                  gain_vs_rule=rv - metrics(x["pnl"])[o], check_vs_saved_test=x["check"]))
            for k in [k for k in pol if k.startswith(f"DRL trained on {LABEL[o]},")]:
                g = rv - metrics(pol[k][0])[o]
                diag.append(dict(cost=c, objective=LABEL[o], agent=k, rule=k_rule, rule_value=rv, drl_value=rv - g,
                                 gain=g, gain_se=float((boot[k_rule][o] - boot[k][o]).std(ddof=1)),
                                 gain_pct=100 * g / rv, mean_cost=float(pol[k][1].mean()), gamma_ratio=pol[k][2],
                                 seeds_beating_rule=sum(s["gain_vs_rule"] > 0 for s in seeds
                                                        if s["cost"] == c and s["objective"] == o),
                                 n_seeds=len(runs[o])))
    df, dg, ds = pd.DataFrame(rows), pd.DataFrame(diag), pd.DataFrame(seeds)
    df.to_csv(OUT / "table_full.csv", index=False)
    dg.to_csv(OUT / "table_own_objective.csv", index=False)
    ds.to_csv(OUT / "seeds.csv", index=False)
    md = ["# Black-Scholes, each method on each objective: test seed 654 (8,192 paths)", "",
          "Tuning and selection on validation (seed 2025). Lower is better. Bootstrap SE in brackets.", "",
          "## DRL vs the rule tuned on the same objective", "",
          "| Cost | Objective | Agent | Rule | DRL | Gain (SE) | Gain % | E[cost] | Gamma ratio | Seeds beating rule |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in dg.iterrows():
        md.append(f"| {r.cost:.1%} | {r.objective} | {r.agent.split(', ', 1)[1]} | {r.rule_value:.2f} | {r.drl_value:.2f} | "
                  f"{r.gain:+.2f} ({r.gain_se:.2f}) | {r.gain_pct:+.1f}% | {r.mean_cost:.2f} | {r.gamma_ratio:.2f} | "
                  f"{r.seeds_beating_rule}/{r.n_seeds} |")
    md += ["", "## Full table", "", "| Cost | Policy | VaR95 | CVaR95 | Mean-Std | E[cost] | Gamma ratio |",
           "|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        md.append(f"| {r.cost:.1%} | {r.policy} | {r['var']:.2f} ({r.var_se:.2f}) | {r.cvar:.2f} ({r.cvar_se:.2f}) | "
                  f"{r.meanstd:.2f} ({r.meanstd_se:.2f}) | {r.mean_cost:.2f} | {r.gamma_ratio:.2f} |")
    md += ["", f"Max |rollout P&L - saved test_pnl| over agents: {ds.check_vs_saved_test.max():.2e}"]
    (OUT / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
